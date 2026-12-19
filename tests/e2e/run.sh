#!/usr/bin/env bash
# End-to-end test without a camera.
#
# Starts a MediaMTX RTSP server in a container, publishes a synthetic H.264 +
# AAC stream to it with ffmpeg, records it with retina-record over TCP and over
# UDP (with RTCP receiver reports on), and checks each recording: frame count,
# a keyframe first, error-free decoding, and the timing SEI records (see check_timing.py). Also
# publishes a stream with B-frames and checks that retina-record refuses it,
# naming B-frames as the cause.
#
# Needs: podman or docker, ffmpeg and ffprobe (with libx264), python3.
#
# Environment:
#   RETINA_RECORD     binary to test (default: target/debug/retina-record,
#                     built with `cargo build` first)
#   CONTAINER_ENGINE  podman or docker (default: whichever is found first)
#   KEEP_WORKDIR=1    keep the recordings and logs for inspection
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)

image=docker.io/bluenviron/mediamtx:1.22.1
# Non-default ports, so as not to collide with an RTSP server already running.
rtsp_port=18554
rtp_port=18000
rtcp_port=18001
url=rtsp://127.0.0.1:$rtsp_port/e2e
fps=25
secs=15

engine=${CONTAINER_ENGINE:-$(command -v podman || command -v docker || true)}
[ -n "$engine" ] || { echo "need podman or docker" >&2; exit 1; }
if [ -z "${RETINA_RECORD:-}" ]; then
    (cd "$root" && cargo build --locked --quiet)
    RETINA_RECORD=$root/target/debug/retina-record
fi

work=$(mktemp -d)
container=retina-record-e2e-$$
ffmpeg_pid=
bframes_pid=
cleanup() {
    [ -n "$ffmpeg_pid" ] && kill "$ffmpeg_pid" 2>/dev/null || true
    [ -n "$bframes_pid" ] && kill "$bframes_pid" 2>/dev/null || true
    "$engine" rm -f "$container" >/dev/null 2>&1 || true
    if [ "${KEEP_WORKDIR:-}" = 1 ]; then echo "kept $work"; else rm -rf "$work"; fi
}
trap cleanup EXIT

# Host networking, as the server sends UDP RTP/RTCP to the client's ports.
"$engine" run -d --name "$container" --network host \
    -e MTX_RTSPADDRESS=:$rtsp_port -e MTX_RTPADDRESS=:$rtp_port -e MTX_RTCPADDRESS=:$rtcp_port \
    -e MTX_RTMP=no -e MTX_HLS=no -e MTX_WEBRTC=no -e MTX_SRT=no -e MTX_MOQ=no \
    "$image" >/dev/null

wait_for() {
    local what=$1; shift
    for _ in $(seq 1 60); do
        if "$@" >/dev/null 2>&1; then return 0; fi
        sleep 0.5
    done
    echo "timed out waiting for $what" >&2
    "$engine" logs "$container" >&2 || true
    exit 1
}
wait_for "the RTSP server" bash -c "</dev/tcp/127.0.0.1/$rtsp_port"

ffmpeg -hide_banner -loglevel error -re \
    -f lavfi -i "testsrc2=size=640x480:rate=$fps" \
    -f lavfi -i "sine=frequency=440:sample_rate=48000" \
    -c:v libx264 -g $((2 * fps)) -tune zerolatency -pix_fmt yuv420p \
    -c:a aac -b:a 64k \
    -f rtsp -rtsp_transport tcp "$url" >"$work/ffmpeg.log" 2>&1 &
ffmpeg_pid=$!
wait_for "the test stream" ffprobe -v error -rtsp_transport tcp -i "$url"

# Without -tune zerolatency, x264 uses B-frames.
bframes_url=${url}-bframes
ffmpeg -hide_banner -loglevel error -re \
    -f lavfi -i "testsrc2=size=640x480:rate=$fps" \
    -c:v libx264 -g $((2 * fps)) -bf 2 -pix_fmt yuv420p \
    -f rtsp -rtsp_transport tcp "$bframes_url" >"$work/ffmpeg-bframes.log" 2>&1 &
bframes_pid=$!
wait_for "the B-frame test stream" ffprobe -v error -rtsp_transport tcp -i "$bframes_url"

status=0
for transport in tcp udp; do
    out=$work/$transport.mp4
    echo "== recording ${secs} s over $transport"
    start=$(date +%s.%N)
    # MediaMTX omits rtptime from RTP-Info, which retina only accepts
    # with --initial-timestamp permissive.
    if ! RUST_LOG=info "$RETINA_RECORD" --url "$url" --transport "$transport" \
        --initial-timestamp permissive --allow-loss --receiver-reports always \
        --duration "$secs" "$out" >"$work/$transport.log" 2>&1; then
        echo "  ERROR: retina-record failed:"; tail -5 "$work/$transport.log"; status=1; continue
    fi
    end=$(date +%s.%N)

    frames=$(ffprobe -v error -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$out")
    audio=$(ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$out")
    # Recording starts at the first keyframe, up to one GOP (2 s) in.
    min_frames=$(((secs - 3) * fps))
    if [ "$frames" -lt "$min_frames" ]; then
        echo "  ERROR: $frames video frames, expected at least $min_frames"; status=1
    fi
    first_flags=$(ffprobe -v error -select_streams v:0 -show_entries packet=flags \
        -read_intervals "%+#1" -of csv=p=0 "$out")
    if [[ "$first_flags" != K* ]]; then
        echo "  ERROR: the first video frame is not a keyframe"; status=1
    fi
    if [ "$audio" != aac ]; then
        echo "  ERROR: audio stream is '$audio', expected aac"; status=1
    fi
    if ! ffmpeg -v error -xerror -i "$out" -f null - 2>"$work/$transport.decode.log" \
        || [ -s "$work/$transport.decode.log" ]; then
        echo "  ERROR: decoding failed:"; head -5 "$work/$transport.decode.log"; status=1
    fi
    python3 -I "$here/check_timing.py" "$out" "$frames" "$fps" "$start" "$end" || status=1
done

echo "== recording a stream with B-frames (must fail, naming them)"
if "$RETINA_RECORD" --url "$bframes_url" --initial-timestamp permissive \
    --duration 5 "$work/bframes.mp4" >"$work/bframes.log" 2>&1; then
    echo "  ERROR: retina-record accepted a stream with B-frames"; status=1
elif ! grep -q "the camera sends B-frames" "$work/bframes.log"; then
    echo "  ERROR: the failure does not name B-frames:"; tail -5 "$work/bframes.log"; status=1
fi

if [ "$status" = 0 ]; then echo "end-to-end test passed"; else echo "end-to-end test FAILED"; fi
exit "$status"
