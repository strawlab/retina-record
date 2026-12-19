# retina-record

[![Crates.io](https://img.shields.io/crates/v/retina-record)](https://crates.io/crates/retina-record)
[![Crate License](https://img.shields.io/crates/l/retina-record.svg)](https://crates.io/crates/retina-record)
[![CI](https://github.com/strawlab/retina-record/actions/workflows/ci.yml/badge.svg)](https://github.com/strawlab/retina-record/actions/workflows/ci.yml)

Command-line application to record MP4 video from RTSP cameras.

Documentation and repository at
[github.com/strawlab/retina-record](https://github.com/strawlab/retina-record).

## Features

* Does not transcode video from the camera but streams the already-encoded H264
  video directly to an .mp4 file. Consequently, CPU usage is minimal.
* Stores additional timing data inline in the .mp4 file. See "Timing data"
  below.
* Based on the [`retina`](https://crates.io/crates/retina) Rust crate to support
  H264 RTSP cameras. B-frames are not supported: turn them off in the camera's
  encoder settings. A recording that fails on them says so. This is the same library underlying [Moonfire
  NVR](https://github.com/scottlamb/moonfire-nvr).
* Written in pure Rust.

## Timing data

`retina-record` saves timing data inline with the video, so that the time at
which each frame was captured can be reconstructed afterwards, for example to
synchronize several cameras. It records the timing information the camera
sends without interpreting it, together with the time at which each piece
arrived at the recording computer. The data are stored in the H.264 video
track as Supplemental Enhancement Information (SEI) messages, which video
players and decoders ignore.

### The clocks involved

Three clocks contribute, and they differ greatly in quality:

1. **The camera's RTP clock.** Every frame carries an RTP timestamp, a 32-bit
   counter that runs at nominally 90 kHz from a random starting value. It is
   driven by the camera's own oscillator, so its true rate differs from 90 kHz
   by the oscillator's error (often tens of parts per million, which adds up
   to tens of milliseconds over ten minutes). By the RTP standard it marks the
   sampling instant of the frame, but which moment a camera actually uses
   (exposure, readout or encoding) is up to its implementation. It wraps
   around every 13.25 hours.
2. **The camera's wall clock.** Every few seconds the camera sends an RTCP
   sender report pairing a wall-clock time (64-bit NTP format, UTC) with the
   RTP timestamp of the same instant. Its accuracy is whatever the camera's
   clock is: excellent on a camera synchronized by PTP or a good NTP client,
   but on many cameras it is free-running, set by hand, or off by whole hours
   or seconds (e.g. local time instead of UTC, or TAI instead of UTC).
3. **The recording computer's clock.** `retina-record` stamps everything it
   receives with the time at which retina read the packet from the network,
   taken from the computer's realtime clock (UTC, NTP format). This is as good
   as that computer's synchronization (NTP: around a millisecond; PTP: better),
   but it includes the delay from capture to arrival: the camera's processing
   and encoding, which is roughly constant for a given camera and settings, plus
   network jitter.

### What is saved

For **every video frame**, a frame record
([strawlab.org/89H](https://strawlab.org/89H/)) with:

- `rtp`: the frame's RTP timestamp, from the camera's RTP clock (1).
- `recv`: when the frame's last packet was read from the network, from the
  recording computer's clock (3).

A recording starts at the first keyframe received; frames before it, which could
not be decoded, are not saved. So the n-th frame a decoder outputs belongs to the
n-th frame record.

For **every RTCP sender report of the video stream**, a sender-report record
([strawlab.org/o8B](https://strawlab.org/o8B/)), placed in front of the frame
record of the next frame, with:

- `ntp`: the camera's wall-clock time (2) of the instant the report describes.
- `rtp`: the RTP timestamp (1) of that same instant.
- `recv`: when the report was read from the network (3).

Only the video stream's sender reports are saved. Other streams, such as
audio, run their own RTP clocks at other rates, so their reports say nothing
about the frames' RTP timestamps.

The `.mp4` container itself carries only relative timing: each frame's
presentation time is its RTP timestamp minus the first frame's, on the
nominal 90 kHz scale. The container's creation times are left at zero. When
no output file name is given, the generated one contains the recording
computer's local start time, to the second.

### Reconstructing frame times

Two routes, which can be combined and cross-checked:

- **From the recording computer's clock.** Fit `recv` against `rtp` over the
  frame records. Delays only ever add, so fit the lower envelope of the points
  (or a robust line through it) rather than a least-squares line: this removes
  network jitter and also measures the true rate of the camera's RTP clock. The
  result is the earliest arrival time of each frame, which is later than its
  capture by the camera's processing latency. That latency is unknown but
  roughly constant for one camera model and configuration. Between cameras of
  different models or settings it can differ by tens of milliseconds, so
  calibrate it, for example by filming a shared event such as an LED flash.
- **From the camera's clock.** If the camera's clock is well synchronized, a
  frame's camera time is the `ntp` of a nearby sender report plus the
  difference in `rtp` divided by the RTP clock rate. Use the sender reports to
  measure that rate (from consecutive `ntp`/`rtp` pairs) rather than assuming
  90 kHz. This avoids the network delay entirely, and if the camera's RTP
  timestamps mark the exposure, it gives the capture time directly.

To judge whether a camera's clock can be trusted, look at `recv - ntp` over
its sender-report records. With both clocks synchronized this is a small,
steady positive network delay. If it is large, drifts, or jumps, the camera's
clock is not usable, and the recording computer's clock is the reference
instead.

Files recorded before version 0.2.3 differ in two ways: their `recv` values
were taken when `retina-record` processed the frame or report, slightly later
than arrival, and their sender-report records may include audio-stream reports
(recognizable because their `rtp` values do not lie on the frames' timeline).

## Installing

Prebuilt binaries for Linux (x86_64 and aarch64, glibc or static musl), macOS
(Intel and Apple silicon) and Windows (x86_64) are attached to each [GitHub
release](https://github.com/strawlab/retina-record/releases). Download and
unpack the archive for your platform, or use an installer script.

On Linux and macOS:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/strawlab/retina-record/releases/latest/download/retina-record-installer.sh | sh
```

On Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/strawlab/retina-record/releases/latest/download/retina-record-installer.ps1 | iex"
```

The installers place `retina-record` in `~/.cargo/bin` and add that to `PATH`
for new shells. On Linux and macOS, set `RETINA_RECORD_UNMANAGED_INSTALL` to
install elsewhere without touching `PATH`, for example system-wide:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/strawlab/retina-record/releases/latest/download/retina-record-installer.sh | sudo env RETINA_RECORD_UNMANAGED_INSTALL=/usr/local/bin sh
```

Or build from source: [install Rust](https://www.rust-lang.org/tools/install),
then run `cargo install retina-record --locked`.

## Running

Here is an example command-line to record from a camera to the file
`output.mp4`. This will run until Ctrl-C is used to stop the program. You will
need to update the URL for your camera and presumably the password and output
filename.

```shell
retina-record --url rtsp://192.168.1.32/cam1/onvif-h264 --username admin --password secret-password output.mp4
```
