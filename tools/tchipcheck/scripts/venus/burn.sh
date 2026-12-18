#!/usr/bin/env bash
# Burn the VENUS AP firmware + input data and capture the CP log.
#
# VENUS uses two UARTs: the burn UART (-b, default /dev/ttyUSB0) and the CP log
# UART (-l, default /dev/ttyUSB1). The log is captured on a separate port, so
# capture starts before cskburn resets the device to avoid losing early output.
#
# Usage:
#   burn.sh -i firmware.bin --input input.bin [-b burn_port] [-l log_port]
#           [-t seconds] -o output_log.txt

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lib.sh"

FIRMWARE=""
INPUT_BIN=""
CAPTURE_SECONDS=15
OUTPUT=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        -i) FIRMWARE="${2:?path required}"; shift 2 ;;
        --input) INPUT_BIN="${2:?path required}"; shift 2 ;;
        -b) BURN_PORT="${2:?port required}"; shift 2 ;;
        -l) LOG_PORT="${2:?port required}"; shift 2 ;;
        -t) CAPTURE_SECONDS="${2:?seconds required}"; shift 2 ;;
        -o) OUTPUT="${2:?path required}"; shift 2 ;;
        -h|--help) echo "Usage: $0 -i firmware.bin --input input.bin [-b burn_port] [-l log_port] [-t secs] -o out.txt"; exit 0 ;;
        *) fail "unknown option: $1" ;;
    esac
done

[ -n "$FIRMWARE" ] || fail "-i firmware.bin is required"
[ -n "$INPUT_BIN" ] || fail "--input input.bin is required"
[ -n "$OUTPUT" ] || fail "-o output_log.txt is required"
if ! [[ "$CAPTURE_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    fail "-t must be a positive integer"
fi

require_file "$FIRMWARE"
require_file "$INPUT_BIN"
[ -x "$CSKBURN_BIN" ] || fail "cskburn not found: $CSKBURN_BIN"
[ -e "$BURN_PORT" ] || fail "burn UART not found: $BURN_PORT"
[ -e "$LOG_PORT" ] || fail "log UART not found: $LOG_PORT"

mkdir -p "$(dirname "$OUTPUT")"

log "Configuring log UART $LOG_PORT at $LOG_BAUD"
stty -F "$LOG_PORT" "$LOG_BAUD" cs8 -cstopb -parenb -echo -ixon -ixoff -crtscts raw \
    2>/dev/null || log "log UART config timed out; using existing config"

if fuser -s "$LOG_PORT" 2>/dev/null; then
    fail "log UART is already in use by another process: $LOG_PORT"
fi

# Start capturing the log UART BEFORE cskburn resets the device.
: > "$OUTPUT"
log "Starting log capture: $LOG_PORT -> $OUTPUT"
cat "$LOG_PORT" >> "$OUTPUT" 2>&1 &
CAPTURE_PID=$!
cleanup_capture() {
    if [ -n "${CAPTURE_PID:-}" ] && kill -0 "$CAPTURE_PID" 2>/dev/null; then
        kill "$CAPTURE_PID" 2>/dev/null || true
        wait "$CAPTURE_PID" 2>/dev/null || true
    fi
}
trap cleanup_capture EXIT INT TERM

burn_cmd=("$CSKBURN_BIN" -s "$BURN_PORT" -b "$CSKBURN_BAUD" -C "$CSKBURN_CHIP"
          "$VENUS_FIRMWARE_FLASH_OFFSET" "$FIRMWARE"
          "$VENUS_INPUT_FLASH_OFFSET" "$INPUT_BIN")

log "Burning firmware + input (chip=$CSKBURN_CHIP baud=$CSKBURN_BAUD)"
if ! "${burn_cmd[@]}"; then
    cleanup_capture
    fail "burning failed"
fi

# Timeout window starts only after cskburn completes.
deadline=$((SECONDS + CAPTURE_SECONDS))
found=0
log "Waiting up to ${CAPTURE_SECONDS}s for marker: $COMPLETION_MARKER"
while [ "$SECONDS" -lt "$deadline" ]; do
    if grep -Fqi "$COMPLETION_MARKER" "$OUTPUT"; then
        found=1
        sleep 1
        break
    fi
    sleep 0.1
done

cleanup_capture
trap - EXIT INT TERM

if [ "$found" -eq 1 ]; then
    log "captured: $OUTPUT"
    exit 0
fi
log "timed out waiting for completion marker: $COMPLETION_MARKER" >&2
exit 1
