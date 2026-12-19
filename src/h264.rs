// SPDX-License-Identifier: MIT OR Apache-2.0

//! What an H.264 stream's sequence parameter set says about frame reordering.

use h264_reader::{
    nal::sps::{PicOrderCntType, SeqParameterSet},
    rbsp::{BitReader, decode_nal},
};

/// How many frames the stream may send ahead of display order: zero when it
/// sends none (no B-frames, or none that are reordered), `None` when its SPS
/// does not say.
///
/// `avcc` is an `AVCDecoderConfigurationRecord`, as
/// [`retina::codec::VideoParameters::extra_data`] gives for H.264.
pub(crate) fn declared_reorder_frames(avcc: &[u8]) -> Option<u32> {
    let sps = parse_first_sps(avcc)?;
    // With picture order count type 2, output order is decoding order.
    if matches!(sps.pic_order_cnt, PicOrderCntType::TypeTwo) {
        return Some(0);
    }
    sps.vui_parameters?
        .bitstream_restrictions
        .map(|r| r.max_num_reorder_frames)
}

fn parse_first_sps(avcc: &[u8]) -> Option<SeqParameterSet> {
    // configurationVersion, profile, compatibility, level, lengthSizeMinusOne,
    // then numOfSequenceParameterSets in the low five bits.
    let num_sps = avcc.get(5)? & 0x1f;
    if avcc.first() != Some(&1) || num_sps == 0 {
        return None;
    }
    let len = usize::from(u16::from_be_bytes([*avcc.get(6)?, *avcc.get(7)?]));
    let nal = avcc.get(8..8 + len)?;
    let rbsp = decode_nal(nal).ok()?;
    SeqParameterSet::from_bits(BitReader::new(&*rbsp)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn avcc(sps: &[u8]) -> Vec<u8> {
        let mut out = vec![1, sps[1], sps[2], sps[3], 0xff, 0xe1];
        out.extend_from_slice(&u16::try_from(sps.len()).unwrap().to_be_bytes());
        out.extend_from_slice(sps);
        out.push(0); // no PPS; not read
        out
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    // 640x480 High-profile SPSs from x264 (ffmpeg -c:v libx264).
    #[test]
    fn x264_without_b_frames() {
        // -tune zerolatency: pic_order_cnt_type 2.
        let sps = hex(X264_NO_B);
        assert_eq!(declared_reorder_frames(&avcc(&sps)), Some(0));
    }

    #[test]
    fn x264_with_b_frames() {
        // -bf 2: pic_order_cnt_type 0, max_num_reorder_frames 2.
        let sps = hex(X264_BF2);
        assert_eq!(declared_reorder_frames(&avcc(&sps)), Some(2));
    }

    #[test]
    fn not_avcc() {
        assert_eq!(declared_reorder_frames(&[]), None);
        assert_eq!(
            declared_reorder_frames(&[1, 0x64, 0, 0x1e, 0xff, 0xe0]),
            None
        );
    }

    const X264_NO_B: &str = "6764001eacb201407b6022000003000200000300651e2c5c90";
    const X264_BF2: &str = "6764001eacd940a03db011000003000100000300320f162d96";
}
