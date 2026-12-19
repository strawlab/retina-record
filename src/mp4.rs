// Copyright (C) 2021 Scott Lamb <slamb@slamb.org>
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `.mp4` writer

use anyhow::{Context, Error, anyhow, bail};
use bytes::{Buf, BufMut, BytesMut};
use clap::Parser;
use futures::{Future, StreamExt};
use retina::{
    client::{SetupOptions, Transport},
    codec::{AudioParameters, CodecItem, ParametersRef, VideoParameters},
};
use serde::{Deserialize, Serialize};
use std::{io::SeekFrom, num::NonZeroU32, path::PathBuf, pin::Pin, sync::Arc};
use tokio::{
    fs::File,
    io::{AsyncSeek, AsyncSeekExt, AsyncWrite, AsyncWriteExt},
};
use tracing::{debug, info, warn};

#[derive(Debug, Parser)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is an independent command-line flag"
)]
pub(crate) struct Opts {
    #[command(flatten)]
    src: super::Source,

    /// Policy for handling the `rtptime` parameter normally seen in the `RTP-Info` header.
    /// One of `default`, `require`, `ignore`, `permissive`.
    #[arg(default_value_t, long)]
    initial_timestamp: retina::client::InitialTimestampPolicy,

    /// Policy for handling unknown ssrcs in RTCP packets: `default`,
    /// `abort-session`, `drop-packets`, or `process-packets`.
    #[arg(default_value_t, long)]
    unknown_rtcp_ssrc: retina::client::UnknownRtcpSsrcPolicy,

    /// Whether to send RTCP receiver reports, which tell the camera about
    /// packet loss and jitter: `default` (currently `never`), `never`, or
    /// `always`.
    ///
    /// RFC 3550 recommends them. Most cameras ignore them, but a camera may use
    /// them to adapt what it sends, which matters mainly with `--transport=udp`.
    #[arg(default_value_t, long)]
    receiver_reports: retina::client::ReceiverReportPolicy,

    /// Policy for handling the `seq` parameter normally seen in the `RTP-Info`
    /// header: `default`, `respect`, `ignore-suspicious-values`, or `ignore`.
    #[arg(default_value_t, long)]
    initial_seq: retina::client::InitialSequenceNumberPolicy,

    /// Policy for the session ID returned by `SETUP`: `default`,
    /// `require-match`, or `use-first` (needed by some broken cameras).
    #[arg(default_value_t, long)]
    session_id: retina::client::SessionIdPolicy,

    /// Local IP address to connect from, for hosts with several addresses
    /// where the default choice has no route back from the camera.
    #[arg(long, value_name = "IP")]
    bind: Option<std::net::IpAddr>,

    /// Don't attempt to include video streams.
    #[arg(long)]
    no_video: bool,

    /// Don't attempt to include audio streams.
    #[arg(long)]
    no_audio: bool,

    /// Don't include supplemental video timing data.
    #[arg(long)]
    no_timing_info: bool,

    /// Allow lost packets mid-stream without aborting.
    #[arg(long)]
    allow_loss: bool,

    /// When to issue a `TEARDOWN` request: `auto`, `always`, or `never`.
    #[arg(default_value_t, long)]
    teardown: retina::client::TeardownPolicy,

    /// Start time
    #[arg(long)]
    start: Option<jiff::civil::Time>,

    /// Duration after which to exit automatically, in seconds.
    #[arg(long, name = "secs")]
    duration: Option<u64>,

    /// The transport to use: `tcp` or `udp` (experimental).
    ///
    /// Note: `--allow-loss` is strongly recommended with `udp`.
    #[arg(default_value_t, long)]
    transport: Transport,

    /// Path to `.mp4` file to write. If not specified, a filename will be
    /// automatically generated.
    out: Option<PathBuf>,
}

/// Returns when retina read a packet from the network, as an NTP timestamp.
///
/// This is taken as the bytes arrive, before depacketization and before any
/// wait for this program to write earlier frames to disk.
fn received_ntp(ctx: &retina::PacketContext) -> retina::NtpTimestamp {
    retina::NtpTimestamp::from(std::time::SystemTime::from(ctx.received_wall()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The conversion used for receive timestamps, as `received_ntp` applies it.
    fn to_ntp(t: jiff::Timestamp) -> retina::NtpTimestamp {
        let since_unix_epoch =
            std::time::Duration::from_nanos(u64::try_from(t.as_nanosecond()).unwrap());
        retina::NtpTimestamp::from(std::time::SystemTime::UNIX_EPOCH + since_unix_epoch)
    }

    const ORIG_STR: &str = "2024-02-17T21:14:34.013+01:00";

    #[test]
    fn test_ntp_roundtrip() {
        let orig: jiff::Timestamp = ORIG_STR.parse().unwrap();
        let ntp_timestamp = to_ntp(orig);
        let display = format!("{ntp_timestamp}");
        let parsed: jiff::Timestamp = display.parse().unwrap();
        assert_eq!(orig, parsed);
    }

    #[test]
    fn ntp_era_rollover() {
        // NTP era 1 starts at 2036-02-07T06:28:16Z; the seconds wrap to 0.
        let orig: jiff::Timestamp = "2036-02-07T06:28:16.5Z".parse().unwrap();
        assert_eq!(to_ntp(orig), retina::NtpTimestamp(1 << 31));
    }

    #[test]
    fn sei_payload_size() {
        // (payload length after the 16-byte uuid, expected payloadSize bytes)
        for (len, expected) in [
            (0, &[16][..]),
            (238, &[254]),
            (239, &[255, 0]),
            (240, &[255, 1]),
            (494, &[255, 255, 0]),
        ] {
            let rbsp = udu_to_rbsp(b"0123456789abcdef", &vec![b'x'; len]);
            assert_eq!(&rbsp[..2], &[0x06, 0x05]);
            assert_eq!(&rbsp[2..2 + expected.len()], expected, "len {len}");
            assert_eq!(rbsp.len(), 2 + expected.len() + 16 + len + 1);
        }
    }

    /// SPS and PPS of a 640x480 x264 stream.
    const SPS: &[u8] = &[
        0x67, 0x64, 0x00, 0x1e, 0xac, 0xd9, 0x40, 0xa0, 0x3d, 0xb0, 0x11, 0x00, 0x00, 0x03, 0x00,
        0x01, 0x00, 0x00, 0x03, 0x00, 0x32, 0x0f, 0x16, 0x2d, 0x96,
    ];
    const PPS: &[u8] = &[0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];

    /// The H.264 sample entry is the one this program wrote with its own
    /// code before switching to retina's builder, byte for byte.
    #[test]
    fn h264_sample_entry() {
        let params = retina::codec::h264::parameters_from_sps_and_pps(
            SPS,
            PPS,
            retina::codec::h26x::Framing::FourByteLength,
        )
        .unwrap();
        let expected = concat!(
            "0000008861766331000000000000000100000000000000000000000000000000",
            "028001e000480000004800000000000000010000000000000000000000000000",
            "0000000000000000000000000000000000000018ffff00000032617663430164",
            "001effe100196764001eacd940a03db011000003000100000300320f162d9601",
            "000668ebe3cb22c0",
        );
        let entry = params.mp4_sample_entry().build().unwrap();
        let hex = entry.iter().fold(String::new(), |mut hex, b| {
            use std::fmt::Write as _;
            write!(hex, "{b:02x}").unwrap();
            hex
        });
        assert_eq!(hex, expected);
    }

    #[test]
    fn test_ntp_decode() {
        let orig: jiff::Timestamp = ORIG_STR.parse().unwrap();
        assert_eq!(
            to_ntp(orig),
            retina::NtpTimestamp(16_824_201_542_114_736_079)
        );
    }
}

/// Writes a box length for everything appended in the supplied scope.
macro_rules! write_box {
    ($buf:expr, $fourcc:expr, $b:block) => {{
        let pos_start = {
            let b: &mut BytesMut = $buf; // type-check.
            b.len()
        };
        let fourcc: &[u8; 4] = $fourcc;
        $buf.extend_from_slice(&[0, 0, 0, 0, fourcc[0], fourcc[1], fourcc[2], fourcc[3]]);
        let r = {
            $b;
        };
        let pos_end = $buf.len();
        let len = pos_end
            .checked_sub(pos_start)
            .expect("a box only grows while it is written");
        $buf[pos_start..pos_start + 4].copy_from_slice(&u32::try_from(len)?.to_be_bytes()[..]);
        r
    }};
}

/// Writes `.mp4` data to a sink.
/// See module-level documentation for details.
pub(crate) struct Mp4Writer<W: AsyncWrite + AsyncSeek + Send + Unpin> {
    mdat_start: u64,
    mdat_pos: u64,
    video_params: Vec<VideoParameters>,

    /// The most recently used 1-based index within `video_params`.
    cur_video_params_sample_description_index: Option<u32>,
    audio_params: Option<Box<AudioParameters>>,
    allow_loss: bool,

    /// The (1-indexed) video sample (frame) number of each sync sample (random access point).
    video_sync_sample_nums: Vec<u32>,

    save_timing_info: bool,
    sender_report: Option<SenderReportInfo>,

    /// Video frames dropped because they came before the first keyframe.
    skipped_before_keyframe: u64,

    video_trak: TrakTracker,
    audio_trak: TrakTracker,
    inner: W,
}

/// Timing information received occasionally via RTCP sender reports
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SenderReportInfo {
    /// Receive timestamp as NTP (Network Time Protocol) timestamp
    recv: u64,
    /// NTP (Network Time Protocol) timestamp as reported by the sender
    ntp: u64,
    /// RTP (Real Time Protocol) timestamp as reported by the sender
    rtp: u32,
}

impl SenderReportInfo {
    const fn uuid() -> &'static [u8; 16] {
        b"strawlab.org/o8B"
    }
    fn from_sender_report(
        orig: &retina::rtcp::SenderReportRef<'_>,
        received: retina::NtpTimestamp,
    ) -> Self {
        let recv = received.0;
        let ntp = orig.ntp_timestamp().0;
        let rtp = orig.rtp_timestamp();
        Self { recv, ntp, rtp }
    }
}

/// Timing information associated with each video frame
#[derive(Debug, Clone, Serialize, Deserialize)]
struct FrameInfo {
    /// Receive timestamp as NTP (Network Time Protocol) timestamp
    recv: u64,
    /// RTP (Real Time Protocol) timestamp as reported by the sender
    rtp: u32,
}

impl FrameInfo {
    const fn uuid() -> &'static [u8; 16] {
        b"strawlab.org/89H"
    }
    fn new(timestamp: retina::Timestamp, received: retina::NtpTimestamp) -> Self {
        let recv = received.0;
        // The RTP timestamp on the wire is the low 32 bits of retina's
        // extended timestamp.
        let rtp = u32::try_from(timestamp.timestamp().rem_euclid(1 << 32))
            .expect("a value modulo 2^32 fits in u32");
        Self { recv, rtp }
    }
}

fn udu_to_rbsp(uuid: &[u8; 16], buf: &[u8]) -> Vec<u8> {
    let size = uuid.len() + buf.len();
    // H.264 7.3.2.3.1: one 0xFF byte per full 255 of payloadSize, then the
    // remainder as the final byte.
    let n255s = size / 255;
    let rem = u8::try_from(size % 255).expect("a remainder modulo 255 fits in u8");

    let size_buf = {
        let mut size_buf = vec![0xff; n255s + 1];
        size_buf[n255s] = rem;
        size_buf
    };

    // uuid_iso_iec_11578

    let final_size = 3 + size_buf.len() + size;
    let mut final_buf = vec![0; final_size];

    final_buf[0] = 0x06; // code 6 - SEI
    final_buf[1] = 0x05; // header type: UserDataUnregistered
    final_buf[2..2 + size_buf.len()].copy_from_slice(&size_buf);
    final_buf[2 + size_buf.len()..2 + size_buf.len() + uuid.len()].copy_from_slice(uuid);
    final_buf[2 + size_buf.len() + uuid.len()..final_size - 1].copy_from_slice(buf);
    final_buf[final_size - 1] = 0x80;
    final_buf
}

/// A chunk: a group of samples that have consecutive byte positions and same sample description.
struct Chunk {
    first_sample_number: u32, // 1-based index
    byte_pos: u64,            // starting byte of first sample
    sample_description_index: u32,
}

/// Tracks the parts of a `trak` atom which are common between video and audio samples.
#[derive(Default)]
struct TrakTracker {
    samples: u32,
    next_pos: Option<u64>,
    chunks: Vec<Chunk>,
    sizes: Vec<u32>,

    /// The durations of samples in a run-length encoding form: (number of samples, duration).
    /// This lags one sample behind calls to `add_sample` because each sample's duration
    /// is calculated using the PTS of the following sample.
    durations: Vec<(u32, u32)>,
    last_pts: Option<i64>,
    tot_duration: u64,
}

impl TrakTracker {
    fn add_sample(
        &mut self,
        sample_description_index: u32,
        byte_pos: u64,
        size: u32,
        timestamp: retina::Timestamp,
        loss: u16,
        allow_loss: bool,
    ) -> Result<(), Error> {
        if self.samples > 0 && loss > 0 && !allow_loss {
            bail!("Lost {loss} RTP packets mid-stream");
        }
        if self.samples > 0 && loss > 0 {
            warn!("Lost {} RTP packets mid-stream", loss);
        }
        self.samples += 1;
        if self.next_pos != Some(byte_pos)
            || self.chunks.last().map(|c| c.sample_description_index)
                != Some(sample_description_index)
        {
            self.chunks.push(Chunk {
                first_sample_number: self.samples,
                byte_pos,
                sample_description_index,
            });
        }
        self.sizes.push(size);
        self.next_pos = Some(byte_pos + u64::from(size));
        if let Some(last_pts) = self.last_pts.replace(timestamp.timestamp()) {
            let duration = timestamp
                .timestamp()
                .checked_sub(last_pts)
                .ok_or_else(|| anyhow!("timestamp overflow"))?;
            self.tot_duration += u64::try_from(duration)
                .with_context(|| format!("timestamp went backwards by {}", -duration))?;
            let duration = u32::try_from(duration)?;
            match self.durations.last_mut() {
                Some((s, d)) if *d == duration => *s += 1,
                _ => self.durations.push((1, duration)),
            }
        }
        Ok(())
    }

    fn finish(&mut self) {
        if self.last_pts.is_some() {
            self.durations.push((1, 0));
        }
    }

    /// Estimates the sum of the variable-sized portions of the data.
    fn size_estimate(&self) -> usize {
        (self.durations.len() * 8) + // stts
        (self.chunks.len() * 12) +   // stsc
        (self.sizes.len() * 4) +     // stsz
        (self.chunks.len() * 4) // stco
    }

    fn write_common_stbl_parts(&self, buf: &mut BytesMut) -> Result<(), Error> {
        // TODO: add an edit list so the video and audio tracks are in sync.
        write_box!(buf, b"stts", {
            buf.put_u32(0);
            buf.put_u32(u32::try_from(self.durations.len())?);
            for (samples, duration) in &self.durations {
                buf.put_u32(*samples);
                buf.put_u32(*duration);
            }
        });
        write_box!(buf, b"stsc", {
            buf.put_u32(0); // version
            buf.put_u32(u32::try_from(self.chunks.len())?);
            let mut prev_sample_number = 1;
            let mut chunk_number = 1;
            if !self.chunks.is_empty() {
                for c in &self.chunks[1..] {
                    buf.put_u32(chunk_number);
                    buf.put_u32(c.first_sample_number - prev_sample_number);
                    buf.put_u32(c.sample_description_index);
                    prev_sample_number = c.first_sample_number;
                    chunk_number += 1;
                }
                buf.put_u32(chunk_number);
                buf.put_u32(self.samples + 1 - prev_sample_number);
                buf.put_u32(1); // sample_description_index
            }
        });
        write_box!(buf, b"stsz", {
            buf.put_u32(0); // version
            buf.put_u32(0); // sample_size
            buf.put_u32(u32::try_from(self.sizes.len())?);
            for s in &self.sizes {
                buf.put_u32(*s);
            }
        });
        write_box!(buf, b"co64", {
            buf.put_u32(0); // version
            buf.put_u32(u32::try_from(self.chunks.len())?); // entry_count
            for c in &self.chunks {
                buf.put_u64(c.byte_pos);
            }
        });
        Ok(())
    }
}

impl<W: AsyncWrite + AsyncSeek + Send + Unpin> Mp4Writer<W> {
    pub(crate) async fn new(
        audio_params: Option<Box<AudioParameters>>,
        allow_loss: bool,
        save_timing_info: bool,
        mut inner: W,
    ) -> Result<Self, Error> {
        let mut buf = BytesMut::new();
        write_box!(&mut buf, b"ftyp", {
            buf.extend_from_slice(&[
                b'i', b's', b'o', b'm', // major_brand
                0, 0, 0, 0, // minor_version
                b'i', b's', b'o', b'm', // compatible_brands[0]
            ]);
        });

        let mut mdat_large_header = [0u8; 16];
        mdat_large_header[0..4].copy_from_slice(&1u32.to_be_bytes()[..]);
        mdat_large_header[4..8].copy_from_slice(b"mdat");
        buf.extend_from_slice(&mdat_large_header[..]);
        let mdat_start = u64::try_from(buf.len())?;
        inner.write_all(&buf).await?;
        Ok(Mp4Writer {
            inner,
            video_params: Vec::new(),
            cur_video_params_sample_description_index: None,
            audio_params,
            allow_loss,
            video_trak: TrakTracker::default(),
            audio_trak: TrakTracker::default(),
            video_sync_sample_nums: Vec::new(),
            save_timing_info,
            sender_report: None,
            skipped_before_keyframe: 0,
            mdat_start,
            mdat_pos: mdat_start,
        })
    }

    pub(crate) async fn finish(mut self) -> Result<(), Error> {
        self.video_trak.finish();
        self.audio_trak.finish();
        let mut buf = BytesMut::with_capacity(
            1024 + self.video_trak.size_estimate()
                + self.audio_trak.size_estimate()
                + 4 * self.video_sync_sample_nums.len(),
        );
        write_box!(&mut buf, b"moov", {
            write_box!(&mut buf, b"mvhd", {
                buf.put_u32(1 << 24); // version
                buf.put_u64(0); // creation_time
                buf.put_u64(0); // modification_time
                buf.put_u32(90000); // timescale
                buf.put_u64(self.video_trak.tot_duration);
                buf.put_u32(0x0001_0000); // rate
                buf.put_u16(0x0100); // volume
                buf.put_u16(0); // reserved
                buf.put_u64(0); // reserved
                for v in &[0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                    buf.put_u32(*v); // matrix
                }
                for _ in 0..6 {
                    buf.put_u32(0); // pre_defined
                }
                buf.put_u32(2); // next_track_id
            });
            if self.video_trak.samples > 0 {
                self.write_video_trak(&mut buf)?;
            }
            if self.audio_trak.samples > 0
                && let Some(audio_params) = &self.audio_params
            {
                self.write_audio_trak(&mut buf, audio_params)?;
            }
        });
        self.inner.write_all(&buf).await?;
        self.inner
            .seek(SeekFrom::Start(self.mdat_start - 8))
            .await?;
        self.inner
            .write_all(&(self.mdat_pos + 16 - self.mdat_start).to_be_bytes()[..])
            .await?;
        Ok(())
    }

    fn write_video_trak(&self, buf: &mut BytesMut) -> Result<(), Error> {
        write_box!(buf, b"trak", {
            write_box!(buf, b"tkhd", {
                buf.put_u32((1 << 24) | 7); // version, flags
                buf.put_u64(0); // creation_time
                buf.put_u64(0); // modification_time
                buf.put_u32(1); // track_id
                buf.put_u32(0); // reserved
                buf.put_u64(self.video_trak.tot_duration);
                buf.put_u64(0); // reserved
                buf.put_u16(0); // layer
                buf.put_u16(0); // alternate_group
                buf.put_u16(0); // volume
                buf.put_u16(0); // reserved
                for v in &[0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                    buf.put_u32(*v); // matrix
                }
                let dims = self.video_params.iter().fold((0, 0), |prev_dims, p| {
                    let dims = p.pixel_dimensions();
                    (
                        std::cmp::max(prev_dims.0, dims.0),
                        std::cmp::max(prev_dims.1, dims.1),
                    )
                });
                let width = u32::from(u16::try_from(dims.0)?) << 16;
                let height = u32::from(u16::try_from(dims.1)?) << 16;
                buf.put_u32(width);
                buf.put_u32(height);
            });
            write_box!(buf, b"mdia", {
                write_box!(buf, b"mdhd", {
                    buf.put_u32(1 << 24); // version
                    buf.put_u64(0); // creation_time
                    buf.put_u64(0); // modification_time
                    buf.put_u32(90000); // timebase
                    buf.put_u64(self.video_trak.tot_duration);
                    buf.put_u32(0x55c4_0000); // language=und + pre-defined
                });
                write_box!(buf, b"hdlr", {
                    buf.extend_from_slice(&[
                        0x00, 0x00, 0x00, 0x00, // version + flags
                        0x00, 0x00, 0x00, 0x00, // pre_defined
                        b'v', b'i', b'd', b'e', // handler = vide
                        0x00, 0x00, 0x00, 0x00, // reserved[0]
                        0x00, 0x00, 0x00, 0x00, // reserved[1]
                        0x00, 0x00, 0x00, 0x00, // reserved[2]
                        0x00, // name, zero-terminated (empty)
                    ]);
                });
                write_box!(buf, b"minf", {
                    write_box!(buf, b"vmhd", {
                        buf.put_u32(1);
                        buf.put_u64(0);
                    });
                    write_box!(buf, b"dinf", {
                        write_box!(buf, b"dref", {
                            buf.put_u32(0);
                            buf.put_u32(1); // entry_count
                            write_box!(buf, b"url ", {
                                buf.put_u32(1); // version, flags=self-contained
                            });
                        });
                    });
                    write_box!(buf, b"stbl", {
                        write_box!(buf, b"stsd", {
                            buf.put_u32(0); // version
                            buf.put_u32(u32::try_from(self.video_params.len())?); // entry_count
                            for p in &self.video_params {
                                // retina writes the codec-specific box: avc1 with
                                // avcC for H.264 (and hvc1 with hvcC for H.265).
                                buf.extend_from_slice(&p.mp4_sample_entry().build()?);
                            }
                        });
                        self.video_trak.write_common_stbl_parts(buf)?;
                        write_box!(buf, b"stss", {
                            buf.put_u32(0); // version
                            buf.put_u32(u32::try_from(self.video_sync_sample_nums.len())?);
                            for n in &self.video_sync_sample_nums {
                                buf.put_u32(*n);
                            }
                        });
                    });
                });
            });
        });
        Ok(())
    }

    fn write_audio_trak(
        &self,
        buf: &mut BytesMut,
        parameters: &AudioParameters,
    ) -> Result<(), Error> {
        write_box!(buf, b"trak", {
            write_box!(buf, b"tkhd", {
                buf.put_u32((1 << 24) | 7); // version, flags
                buf.put_u64(0); // creation_time
                buf.put_u64(0); // modification_time
                buf.put_u32(2); // track_id
                buf.put_u32(0); // reserved
                buf.put_u64(self.audio_trak.tot_duration);
                buf.put_u64(0); // reserved
                buf.put_u16(0); // layer
                buf.put_u16(0); // alternate_group
                buf.put_u16(0); // volume
                buf.put_u16(0); // reserved
                for v in &[0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                    buf.put_u32(*v); // matrix
                }
                buf.put_u32(0); // width
                buf.put_u32(0); // height
            });
            write_box!(buf, b"mdia", {
                write_box!(buf, b"mdhd", {
                    buf.put_u32(1 << 24); // version
                    buf.put_u64(0); // creation_time
                    buf.put_u64(0); // modification_time
                    buf.put_u32(parameters.clock_rate());
                    buf.put_u64(self.audio_trak.tot_duration);
                    buf.put_u32(0x55c4_0000); // language=und + pre-defined
                });
                write_box!(buf, b"hdlr", {
                    buf.extend_from_slice(&[
                        0x00, 0x00, 0x00, 0x00, // version + flags
                        0x00, 0x00, 0x00, 0x00, // pre_defined
                        b's', b'o', b'u', b'n', // handler = soun
                        0x00, 0x00, 0x00, 0x00, // reserved[0]
                        0x00, 0x00, 0x00, 0x00, // reserved[1]
                        0x00, 0x00, 0x00, 0x00, // reserved[2]
                        0x00, // name, zero-terminated (empty)
                    ]);
                });
                write_box!(buf, b"minf", {
                    write_box!(buf, b"smhd", {
                        buf.extend_from_slice(&[
                            0x00, 0x00, 0x00, 0x00, // version + flags
                            0x00, 0x00, // balance
                            0x00, 0x00, // reserved
                        ]);
                    });
                    write_box!(buf, b"dinf", {
                        write_box!(buf, b"dref", {
                            buf.put_u32(0);
                            buf.put_u32(1); // entry_count
                            write_box!(buf, b"url ", {
                                buf.put_u32(1); // version, flags=self-contained
                            });
                        });
                    });
                    write_box!(buf, b"stbl", {
                        write_box!(buf, b"stsd", {
                            buf.put_u32(0); // version
                            buf.put_u32(1); // entry_count
                            buf.extend_from_slice(
                                &parameters
                                    .mp4_sample_entry()
                                    .build()
                                    .context("selected audio streams have an .mp4 sample entry")?,
                            );
                        });
                        self.audio_trak.write_common_stbl_parts(buf)?;

                        // AAC requires two samples (really, each is a set of 960 or 1024 samples)
                        // to decode accurately. See
                        // https://developer.apple.com/library/archive/documentation/QuickTime/QTFF/QTFFAppenG/QTFFAppenG.html .
                        write_box!(buf, b"sgpd", {
                            // BMFF section 8.9.3: SampleGroupDescriptionBox
                            buf.put_u32(0); // version
                            buf.extend_from_slice(b"roll"); // grouping type
                            buf.put_u32(1); // entry_count
                            // BMFF section 10.1: AudioRollRecoveryEntry
                            buf.put_i16(-1); // roll_distance
                        });
                        write_box!(buf, b"sbgp", {
                            // BMFF section 8.9.2: SampleToGroupBox
                            buf.put_u32(0); // version
                            buf.extend_from_slice(b"roll"); // grouping type
                            buf.put_u32(1); // entry_count
                            buf.put_u32(self.audio_trak.samples);
                            buf.put_u32(1); // group_description_index
                        });
                    });
                });
            });
        });
        Ok(())
    }

    fn enqueue_sender_report(
        &mut self,
        sr: &retina::rtcp::SenderReportRef<'_>,
        received: retina::NtpTimestamp,
    ) {
        let sri = SenderReportInfo::from_sender_report(sr, received);

        if let Some(old_sri) = self.sender_report.replace(sri.clone()) {
            tracing::warn!(
                "Second service report received prior to receiving a new \
            video frame. Old {old_sri:?}, new {sri:?}"
            );
        }
    }

    async fn video(
        &mut self,
        stream: &retina::client::Stream,
        frame: retina::codec::VideoFrame,
    ) -> Result<(), Error> {
        // Start the file at a keyframe. Frames before it cannot be decoded,
        // and decoders drop them, which would shift decoded frame numbers
        // against the per-frame timing records.
        if self.video_trak.samples == 0 {
            if !frame.is_random_access_point() {
                self.skipped_before_keyframe += 1;
                return Ok(());
            }
            if self.skipped_before_keyframe > 0 {
                info!(
                    "Skipped {} video frames received before the first keyframe",
                    self.skipped_before_keyframe
                );
            }
        }
        let timing_info_buf = if self.save_timing_info {
            // For every frame, we write additional timing information.
            let mut buf = {
                // The frame is complete when its last packet arrives.
                let received = received_ntp(frame.end_ctx());
                let json_buf = serde_json::to_vec(&FrameInfo::new(frame.timestamp(), received))?;
                let rbsp_buf = udu_to_rbsp(FrameInfo::uuid(), &json_buf);
                // Because RBSP is JSON and header, emulation protection is not
                // needed because there are no consecutive null bytes. Thus, the
                // RBSP is the EBSP for this case.
                let ebsp_buf = rbsp_buf;
                buf_to_avcc(&ebsp_buf)?
            };

            // When we have recieved a service report, write that information, too.
            if let Some(sr) = self.sender_report.take() {
                let json_buf = serde_json::to_vec(&sr)?;
                let rbsp_buf = udu_to_rbsp(SenderReportInfo::uuid(), &json_buf);
                // Because RBSP is JSON and header, emulation protection is not
                // needed because there are no consequtive null bytes. Thus, the
                // RBSP is the EBSP for this case.
                let ebsp_buf = rbsp_buf;
                let head = buf_to_avcc(&ebsp_buf)?;

                // Make the service report buffer come first as we received it
                // first. Then extend the buffer with the frame info.
                let tail = std::mem::replace(&mut buf, head);
                buf.extend(tail);
            }
            buf
        } else {
            vec![]
        };

        tracing::trace!(
            "{}: {}-byte video frame",
            &frame.timestamp(),
            frame.data().remaining(),
        );
        let sample_description_index = if let (Some(i), false) = (
            self.cur_video_params_sample_description_index,
            frame.has_new_parameters(),
        ) {
            // Use the most recent sample description index for most frames, without having to
            // scan through self.video_sample_index.
            i
        } else {
            match stream.parameters() {
                Some(ParametersRef::Video(params)) => {
                    tracing::info!("new video params: {:?}", params);
                    let pos = self.video_params.iter().position(|p| p == params);
                    if let Some(pos) = pos {
                        u32::try_from(pos + 1)?
                    } else {
                        self.video_params.push(params.clone());
                        u32::try_from(self.video_params.len())?
                    }
                }
                None => {
                    debug!("Discarding video frame received before parameters");
                    return Ok(());
                }
                _ => unreachable!(),
            }
        };
        self.cur_video_params_sample_description_index = Some(sample_description_index);
        let size = u32::try_from(timing_info_buf.len() + frame.data().remaining())?;
        self.video_trak.add_sample(
            sample_description_index,
            self.mdat_pos,
            size,
            frame.timestamp(),
            frame.loss(),
            self.allow_loss,
        )?;
        self.mdat_pos = self
            .mdat_pos
            .checked_add(u64::from(size))
            .ok_or_else(|| anyhow!("mdat_pos overflow"))?;
        if frame.is_random_access_point() {
            self.video_sync_sample_nums.push(self.video_trak.samples);
        }
        if !timing_info_buf.is_empty() {
            self.inner.write_all(&timing_info_buf).await?;
        }
        self.inner.write_all(frame.data()).await?;
        Ok(())
    }

    async fn audio(&mut self, frame: retina::codec::AudioFrame) -> Result<(), Error> {
        tracing::trace!(
            "{}: {}-byte audio frame",
            frame.timestamp(),
            frame.data().remaining()
        );
        let size = u32::try_from(frame.data().remaining())?;
        self.audio_trak.add_sample(
            /* sample_description_index */ 1,
            self.mdat_pos,
            size,
            frame.timestamp(),
            frame.loss(),
            self.allow_loss,
        )?;
        self.mdat_pos = self
            .mdat_pos
            .checked_add(u64::from(size))
            .ok_or_else(|| anyhow!("mdat_pos overflow"))?;
        self.inner.write_all(frame.data()).await?;
        Ok(())
    }
}

/// Adds the likely cause to a session error where one is known.
///
/// retina refuses an RTP timestamp that steps backwards, before the frame it
/// starts reaches us. A camera that sends B-frames does exactly that: frames
/// arrive in decoding order, so one shown before its predecessor carries an
/// earlier timestamp. The stream's SPS usually says whether it reorders frames.
fn explain_session_error(
    e: retina::Error,
    session: &retina::client::Demuxed,
    video_stream_i: Option<usize>,
) -> Error {
    // retina's error is opaque; its message is all there is to go on.
    if !e.to_string().contains("Timestamp jumped -") {
        return e.into();
    }
    let video_params = video_stream_i.and_then(|i| match session.streams()[i].parameters() {
        Some(ParametersRef::Video(p)) => Some(p),
        _ => None,
    });
    let reorder = video_params.and_then(|p| crate::h264::declared_reorder_frames(p.extra_data()));
    match reorder {
        Some(0) => e.into(),
        Some(n) => Error::new(e).context(format!(
            "the camera sends B-frames: its H.264 stream declares up to {n} reordered \
             frames, which arrive in decoding order with timestamps stepping backwards. \
             retina-record does not support B-frames; turn them off in the camera's \
             encoder settings"
        )),
        None => Error::new(e).context(
            "a timestamp stepping backwards like this is what B-frames cause: they arrive \
             in decoding order rather than display order. retina-record does not support \
             B-frames; if the camera's encoder uses them, turn them off",
        ),
    }
}

/// Copies packets from `session` to `mp4` without handling any cleanup on error.
async fn copy<'a>(
    opts: &'a Opts,
    session: &'a mut retina::client::Demuxed,
    video_stream_i: Option<usize>,
    stop_signal: Pin<Box<dyn Future<Output = Result<(), std::io::Error>>>>,
    mp4: &'a mut Mp4Writer<File>,
) -> Result<(), Error> {
    let sleep = match opts.duration {
        Some(secs) => {
            futures::future::Either::Left(tokio::time::sleep(std::time::Duration::from_secs(secs)))
        }
        None => futures::future::Either::Right(futures::future::pending()),
    };
    tokio::pin!(stop_signal);
    tokio::pin!(sleep);
    loop {
        tokio::select! {
            pkt = session.next() => {
                let pkt = pkt.ok_or_else(|| anyhow!("RTSP session demuxer received end of stream"))?;
                let pkt = pkt.map_err(|e| explain_session_error(e, session, video_stream_i))?;
                match pkt {
                    CodecItem::VideoFrame(f) => {
                        let stream = &session.streams()[f.stream_id()];
                        let start_ctx = *f.start_ctx();
                        mp4.video(stream, f).await.with_context(
                            || format!("Error processing video frame starting with {start_ctx}"))?;
                    },
                    CodecItem::AudioFrame(f) => {
                        let ctx = *f.ctx();
                        mp4.audio(f).await.with_context(
                            || format!("Error processing audio frame, {ctx}"))?;
                    },
                    CodecItem::Rtcp(rtcp) => {
                        if let (Some(t), Some(Ok(Some(sr)))) = (rtcp.rtp_timestamp(), rtcp.pkts().next().map(retina::rtcp::PacketRef::as_sender_report)) {
                            tracing::debug!("{}: SR ts={}", t, sr.ntp_timestamp());
                            // Only the video stream's reports relate the frames'
                            // RTP timestamps to the camera's wall clock; other
                            // streams have their own RTP clocks.
                            if Some(rtcp.stream_id()) == video_stream_i {
                                mp4.enqueue_sender_report(&sr, received_ntp(rtcp.ctx()));
                            }
                        }
                    },
                    _ => {},
                }
            },
            _ = &mut stop_signal => {
                info!("Stopping due to signal");
                break;
            },
            () = &mut sleep => {
                info!("Stopping after {} seconds", opts.duration.unwrap_or_default());
                break;
            },
        }
    }
    Ok(())
}

/// Writes the `.mp4`, including trying to finish or clean up the file.
async fn write_mp4(
    out_path: &std::path::Path,
    opts: &Opts,
    session: retina::client::Session<retina::client::Described>,
    video_stream_i: Option<usize>,
    audio_params: Option<Box<AudioParameters>>,
    stop_signal: Pin<Box<dyn Future<Output = Result<(), std::io::Error>>>>,
) -> Result<(), Error> {
    // Append into a filename suffixed with ".partial", then try to either rename it into
    // place if it's complete or delete it otherwise.
    const PARTIAL_SUFFIX: &str = ".partial";

    let mut session = session
        .play(
            retina::client::PlayOptions::default()
                .initial_timestamp(opts.initial_timestamp)
                .initial_seq(opts.initial_seq)
                .enforce_timestamps_with_max_jump_secs(NonZeroU32::new(10).expect("10 is nonzero"))
                .unknown_rtcp_ssrc(opts.unknown_rtcp_ssrc),
        )
        .await?
        .demuxed()?;

    let mut tmp_filename = out_path.as_os_str().to_owned();
    tmp_filename.push(PARTIAL_SUFFIX); // OsString::push doesn't put in a '/', unlike PathBuf::.
    let tmp_filename: PathBuf = tmp_filename.into();
    let out = File::create(&tmp_filename).await?;
    let save_timing_info = !opts.no_timing_info;
    let mut mp4 = Mp4Writer::new(audio_params, opts.allow_loss, save_timing_info, out).await?;
    let result = copy(opts, &mut session, video_stream_i, stop_signal, &mut mp4).await;
    if let Err(e) = result {
        // Log errors about finishing, returning the original error.
        if let Err(e) = mp4.finish().await {
            tracing::error!(".mp4 finish failed: {}", e);
            if let Err(e) = tokio::fs::remove_file(&tmp_filename).await {
                tracing::error!("and removing .mp4 failed too: {}", e);
            }
        } else if let Err(e) = tokio::fs::rename(&tmp_filename, out_path).await {
            tracing::error!("unable to move completed .mp4 into place: {}", e);
        }
        Err(e)
    } else {
        // Directly return errors about finishing.
        if let Err(e) = mp4.finish().await {
            tracing::error!(".mp4 finish failed: {}", e);
            if let Err(e) = tokio::fs::remove_file(&tmp_filename).await {
                tracing::error!("and removing .mp4 failed too: {}", e);
            }
            Err(e)
        } else {
            tokio::fs::rename(&tmp_filename, out_path).await?;
            Ok(())
        }
    }
}

fn buf_to_avcc(nal: &[u8]) -> Result<Vec<u8>, std::num::TryFromIntError> {
    let sz = u32::try_from(nal.len())?;
    let mut result = vec![0u8; nal.len() + 4];
    result[0..4].copy_from_slice(&sz.to_be_bytes());
    result[4..].copy_from_slice(nal);
    Ok(result)
}

/// Convert IP address to camera name via reverse DNS lookup.
///
/// If the reverse lookup fails, convert the IP adress to a string.
async fn reverse_lookup(ip: std::net::IpAddr) -> anyhow::Result<String> {
    let resolver = hickory_resolver::TokioResolver::builder_tokio()?.build()?;
    let response = resolver.reverse_lookup(ip).await;
    match response {
        Ok(r) => {
            // The answer's owner name is the `in-addr.arpa`/`ip6.arpa` name
            // that was queried; the host name is the target of the PTR record.
            let host = r.answers().iter().find_map(|record| match &record.data {
                hickory_resolver::proto::rr::RData::PTR(ptr) => Some(ptr.0.to_utf8()),
                _ => None,
            });
            if let Some(firstname) = host
                .as_deref()
                .and_then(|h| h.split('.').next())
                .filter(|n| !n.is_empty())
            {
                return Ok(firstname.to_string());
            }
        }
        Err(e) => {
            tracing::warn!("Ignoring DNS reverse lookup error: {e}");
        }
    }

    match ip {
        std::net::IpAddr::V4(_) => Ok(format!("ipv4-{ip}").replace('.', "-")),
        std::net::IpAddr::V6(_) => Ok(format!("ipv6-{ip}").replace(':', "-")),
    }
}

/// Convert a URL to a (camera) name.
///
/// Ideally, the host name in the URL will have
async fn url2name(url: &url::Url) -> anyhow::Result<String> {
    let host = url.host().ok_or_else(|| anyhow!("URL {url} has no host"))?;
    let name = match host {
        url::Host::Domain(name) => {
            // Is the host an IP address or, ideally, a name?
            let name = match std::str::FromStr::from_str(name) {
                // Convert IP address to camera name via reverse DNS lookup.
                Ok(ip) => reverse_lookup(ip).await?,
                // Use the name directly
                Err(_e) => name.to_string(),
            };
            name.split_once('.')
                .map_or(name.as_str(), |(first, _)| first)
                .to_string()
        }
        // Convert IP address to camera name via reverse DNS lookup.
        url::Host::Ipv4(ip) => reverse_lookup(std::net::IpAddr::V4(ip)).await?,
        url::Host::Ipv6(ip) => reverse_lookup(std::net::IpAddr::V6(ip)).await?,
    };
    Ok(name)
}

#[expect(
    clippy::too_many_lines,
    reason = "one linear sequence of setup steps, each logged as it happens"
)]
pub(crate) async fn run(opts: Opts) -> Result<(), Error> {
    if matches!(opts.transport, Transport::Udp(_)) && !opts.allow_loss {
        warn!("Using --transport=udp without strongly recommended --allow-loss!");
    }

    let now = jiff::ZonedDateTime::now();
    let start = if let Some(start) = opts.start {
        let dt = now.date().to_datetime(start);
        now.time_zone()
            .to_ambiguous_zoned_datetime(dt)
            .unambiguous()
            .with_context(|| format!("Start time {dt} is ambiguous or skipped in local time"))?
    } else {
        now.clone()
    };
    let wait_dur = now.duration_until(&start);

    let out_path = if let Some(fname) = &opts.out {
        fname.clone()
    } else {
        let cam_name = url2name(&opts.src.url).await?;
        tracing::info!("No MP4 output name given. Discovered camera name: \"{cam_name}\".");
        PathBuf::from(format!(
            "movie{}_{cam_name}.mp4",
            start.strftime("%Y%m%d_%H%M%S"),
        ))
    };
    tracing::info!("Will save MP4 file to: \"{}\"", out_path.display());

    if wait_dur.is_negative() {
        anyhow::bail!("Start time already passed.");
    }
    if wait_dur.is_positive() {
        info!(
            "Start time specified as {start}. Waiting {} seconds.",
            wait_dur.as_secs()
        );
        loop {
            if jiff::Timestamp::now() >= start.timestamp() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
    }

    let creds = super::creds(opts.src.username.clone(), opts.src.password.clone());
    let stop_signal = Box::pin(tokio::signal::ctrl_c());
    let session_group = Arc::new(retina::client::SessionGroup::default());
    let mut session = retina::client::Session::describe(
        opts.src.url.clone(),
        retina::client::SessionOptions::default()
            .creds(creds)
            .session_group(session_group.clone())
            .user_agent(format!("retina-record/{}", env!("CARGO_PKG_VERSION")))
            .teardown(opts.teardown)
            .receiver_reports(opts.receiver_reports)
            .session_id(opts.session_id)
            .bind(opts.bind),
    )
    .await?;
    let video_stream_i = if opts.no_video {
        tracing::info!("Ignoring video streams (if any) because of --no-video");
        None
    } else {
        let s = session.streams().iter().position(|s| {
            if s.media() == "video" {
                if s.encoding_name() == "h264" {
                    tracing::info!("Using h264 video stream");
                    return true;
                }
                tracing::info!(
                    "Ignoring {} video stream because it's unsupported",
                    s.encoding_name(),
                );
            }
            false
        });
        if s.is_none() {
            tracing::info!("No suitable video stream found");
        }
        s
    };
    if let Some(i) = video_stream_i {
        session
            .setup(i, SetupOptions::default().transport(opts.transport.clone()))
            .await?;
    }
    let audio_stream = if opts.no_audio {
        tracing::info!("Ignoring audio streams (if any) because of --no-audio");
        None
    } else {
        let s = session
            .streams()
            .iter()
            .enumerate()
            .find_map(|(i, s)| match s.parameters() {
                // Only consider audio streams that can produce a .mp4 sample
                // entry.
                Some(ParametersRef::Audio(a)) if a.mp4_sample_entry().build().is_ok() => {
                    tracing::info!("Using {} audio stream (rfc 6381 codec {})", s.encoding_name(), a.rfc6381_codec().unwrap_or("unknown"));
                    Some((i, Box::new(a.clone())))
                }
                _ if s.media() == "audio" => {
                    tracing::info!("Ignoring {} audio stream because it can't be placed into a .mp4 file without transcoding", s.encoding_name());
                    None
                }
                _ => None,
            });
        if s.is_none() {
            tracing::info!("No suitable audio stream found");
        }
        s
    };
    if let Some((i, _)) = audio_stream {
        session
            .setup(i, SetupOptions::default().transport(opts.transport.clone()))
            .await?;
    }
    if video_stream_i.is_none() && audio_stream.is_none() {
        bail!("Exiting because no video or audio stream was selected; see info log messages above");
    }
    let result = write_mp4(
        &out_path,
        &opts,
        session,
        video_stream_i,
        audio_stream.map(|(_i, p)| p),
        stop_signal,
    )
    .await;
    if result.is_err() {
        tracing::error!("Writing MP4 failed. Taking down RTSP session.");
    }

    // Session has now been dropped, on success or failure. A TEARDOWN should
    // be pending if necessary. session_group.await_teardown() will wait for it.
    if let Err(e) = session_group.await_teardown().await {
        tracing::error!("TEARDOWN failed: {}", e);
    }
    result
}

#[cfg(test)]
mod dns_test {
    #[tokio::test]
    #[ignore = "needs network access"]
    async fn reverse_lookup_uses_ptr_target() {
        let name = super::reverse_lookup("8.8.8.8".parse().unwrap())
            .await
            .unwrap();
        assert_eq!(name, "dns");
    }
}
