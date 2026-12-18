#!/bin/bash
# Burn a combined flash image and capture the firmware run log.
#
# Usage:
#   burn.sh -p venus|arcs|venusa -b /dev/ttyACM0 [-t 15] -i flash_image.bin -o output_log.txt
#
# The image (firmware + model + inputs) is burned at 0x0 with the programmer
# configured under deps/<platform>; the runtime log is captured until the
# completion marker or timeout.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_CRC_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
THINKER_ROOT="${THINKER_ROOT:-$(cd "$AUTO_CRC_ROOT/../.." && pwd)}"

PLATFORM="arcs"
BURN_PORT=""
CAPTURE_SECONDS="15"
IMAGE_FILE=""
OUTPUT_FILE=""

usage() {
    echo "Usage: $0 -p venus|arcs|venusa -b PORT [-t seconds] -i flash_image.bin -o output_log.txt"
    exit 1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -p) PLATFORM="${2:-}"; shift 2 ;;
        -b) BURN_PORT="${2:-}"; shift 2 ;;
        -t) CAPTURE_SECONDS="${2:-}"; shift 2 ;;
        -i) IMAGE_FILE="${2:-}"; shift 2 ;;
        -o) OUTPUT_FILE="${2:-}"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Error: unknown option: $1" >&2; usage ;;
    esac
done

case "$PLATFORM" in
    venus|arcs|venusa) ;;
    *) echo "Error: unsupported platform: $PLATFORM" >&2; exit 1 ;;
esac
[ -n "$BURN_PORT" ] || { echo "Error: -b PORT required" >&2; usage; }
[ -n "$IMAGE_FILE" ] || { echo "Error: -i IMAGE required" >&2; usage; }
[ -n "$OUTPUT_FILE" ] || { echo "Error: -o OUTPUT required" >&2; usage; }
[ -f "$IMAGE_FILE" ] || { echo "Error: image not found: $IMAGE_FILE" >&2; exit 1; }
if ! [[ "$CAPTURE_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: -t must be a positive integer" >&2; exit 1
fi

if [ "$PLATFORM" = "venus" ]; then
    # VENUS burns two partitions over separate burn/log UARTs; see
    # scripts/venus/burn.sh, invoked by checker.py check_venus.
    echo "Error: VENUS uses scripts/venus/burn.sh (see checker.py check_venus)" >&2
    exit 1
fi

config="$THINKER_ROOT/deps/$PLATFORM/chipcheck.env"
[ -f "$config" ] || { echo "Error: board configuration not found: $config" >&2; exit 1; }
# The platform-specific programmer path and baud rates live in deps/<platform>.
source "$config"
tool="${CHIPCHECK_BURN_TOOL:?missing programmer in $config}"
if [ "$PLATFORM" = "venusa" ]; then
    tool="${CSKBURN_VENUSA:-$tool}"
else
    tool="${CSKBURN:-$tool}"
fi
chip="${CHIPCHECK_CHIP:?missing chip in $config}"
burn_baud="${CHIPCHECK_BURN_BAUD:?missing burn baud in $config}"
log_baud="${CHIPCHECK_LOG_BAUD:?missing log baud in $config}"
[ -x "$tool" ] || { echo "Error: cskburn not found: $tool" >&2; exit 1; }

completion_pattern() { printf '%s' "test_${PLATFORM} forward success"; }

capture_log() {
    python3 "$SCRIPT_DIR/capture_serial.py" \
        "$BURN_PORT" "$OUTPUT_FILE" --baud "$log_baud" --timeout "$CAPTURE_SECONDS" \
        --marker "$(completion_pattern)" \
        --chip "$PLATFORM" --cskburn "$tool" 2>&1
}

mkdir -p "$(dirname "$OUTPUT_FILE")"

timeout 1 cat "$BURN_PORT" > /dev/null 2>&1 || true

echo "Burning $IMAGE_FILE to $BURN_PORT ($chip, ${burn_baud} baud)"
if ! "$tool" -s "$BURN_PORT" -b "$burn_baud" -C "$chip" 0x0 "$IMAGE_FILE"; then
    echo "Error: burning failed" >&2
    exit 1
fi

: > "$OUTPUT_FILE"
if ! capture_log; then
    echo "Error: timed out waiting for completion marker: $(completion_pattern)" >&2
    exit 1
fi
echo "captured: $OUTPUT_FILE"
exit 0
