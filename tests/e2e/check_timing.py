#!/usr/bin/env python3
"""Checks the timing SEI records that retina-record writes into an .mp4 file.

Usage: check_timing.py FILE.mp4 EXPECTED_FRAMES FRAME_RATE START_UNIX END_UNIX

Every video frame must carry one frame record (strawlab.org/89H), the RTP
timestamps must advance by exactly one frame interval of the 90 kHz clock,
the receive times must lie within the recording's wall-clock window and
advance at the frame rate on average, and there must be at least two
sender-report records (strawlab.org/o8B), every one of them from the video
stream and received shortly after its ntp time (the test's camera shares
this machine's clock).
"""

import json
import statistics
import struct
import sys

NTP_UNIX_OFFSET = 2_208_988_800
FRAME_UUID = b"strawlab.org/89H"
SR_UUID = b"strawlab.org/o8B"


def ntp_to_unix(v):
    return (v >> 32) - NTP_UNIX_OFFSET + (v & 0xFFFF_FFFF) / 2**32


def records(data, uuid):
    """Finds the SEI user_data_unregistered NAL units carrying `uuid`."""
    found = []
    i = 0
    while (i := data.find(uuid, i)) != -1:
        # length-prefixed NAL: [u32 length] 06 05 [payloadSize] uuid json 80
        size = 0
        j = i - 1
        while data[j - 1] == 0xFF:  # payloadSize bytes before the last one
            j -= 1
        k = j
        while k < i:
            size += data[k]
            k += 1
        assert data[j - 2 : j] == b"\x06\x05", f"not an SEI at {i}"
        nal_len = struct.unpack(">I", data[j - 6 : j - 2])[0]
        payload = data[i : i + size]
        assert len(payload) == size and size > 16
        assert nal_len == 2 + (i - j) + size + 1, f"NAL length mismatch at {i}"
        assert data[i + size] == 0x80, f"missing RBSP trailing bits at {i}"
        found.append(json.loads(payload[16:]))
        i += size
    return found


def main():
    path, expected_frames, fps, start, end = sys.argv[1:]
    expected_frames, fps, start, end = int(expected_frames), float(fps), float(start), float(end)
    data = open(path, "rb").read()
    frames = records(data, FRAME_UUID)
    srs = records(data, SR_UUID)
    errors = []
    if len(frames) != expected_frames:
        errors.append(f"{len(frames)} frame records for {expected_frames} frames")
    if len(frames) < 2:
        print(f"{path}: {len(frames)} frame records\n  ERROR: " + "\n  ERROR: ".join(errors))
        sys.exit(1)
    if len(srs) < 2:
        errors.append(f"{len(srs)} sender-report records, expected at least 2")
    step = round(90_000 / fps)
    rtp_steps = {(b["rtp"] - a["rtp"]) % 2**32 for a, b in zip(frames, frames[1:])}
    if rtp_steps != {step}:
        errors.append(f"RTP timestamp steps {sorted(rtp_steps)}, expected {step}")
    # Sender reports must come from the video stream: on the frames' RTP
    # timeline (within a second of some frame), and with an RTP clock that
    # runs at about 90 kHz against the camera's NTP clock. The tolerance is
    # loose because the test's "camera" (MediaMTX fed by ffmpeg) is a poor
    # clock on a busy machine: it derives its reports from when packets
    # arrive, so a publisher that stalls and catches up skews the rate by
    # a percent or so. A 48 kHz audio clock is still far outside it.
    frame_rtps = [f["rtp"] for f in frames]
    for sr in srs:
        nearest = min(min((sr["rtp"] - r) % 2**32, (r - sr["rtp"]) % 2**32) for r in frame_rtps)
        if nearest > 90_000:
            errors.append(f"sender report with rtp {sr['rtp']} is not on the video timeline")
    for a, b in zip(srs, srs[1:]):
        rate = ((b["rtp"] - a["rtp"]) % 2**32) / (ntp_to_unix(b["ntp"]) - ntp_to_unix(a["ntp"]))
        if abs(rate - 90_000) > 1_800:
            errors.append(f"sender reports imply an RTP clock of {rate:.0f} Hz, expected 90000")
    # The camera runs on this machine, so its NTP clock is ours: each
    # report's ntp must be close to when it was received.
    sr_lags = [ntp_to_unix(sr["recv"]) - ntp_to_unix(sr["ntp"]) for sr in srs]
    for lag in sr_lags:
        if not 0 <= lag < 0.5:
            errors.append(f"sender report received {lag * 1e3:.1f} ms after its ntp time")
    recv = [ntp_to_unix(f["recv"]) for f in frames]
    if not all(start <= t <= end for t in recv):
        errors.append(f"receive times outside [{start}, {end}]")
    intervals = [b - a for a, b in zip(recv, recv[1:])]
    median = statistics.median(intervals)
    if abs(median - 1 / fps) > 0.2 / fps:
        errors.append(f"median receive interval {median * 1e3:.2f} ms, expected {1e3 / fps:.2f} ms")
    print(
        f"{path}: {len(frames)} frame records, {len(srs)} sender-report records, "
        f"median receive interval {median * 1e3:.2f} ms, "
        f"sender reports received {max(sr_lags, default=0) * 1e3:.1f} ms after their ntp at most"
    )
    for e in errors:
        print(f"  ERROR: {e}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
