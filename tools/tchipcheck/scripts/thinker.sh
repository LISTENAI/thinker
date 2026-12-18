#!/bin/bash
# Run the host-side thinker simulation and capture its CRC log.
#
# Usage:
#   thinker.sh -p venus|arcs|venusa -m model.bin -o output_log.txt input0.bin [input1.bin ...]
#
# Builds the host runner first if <thinker>/<platform>-bin/test_thinker is
# missing.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_CRC_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
THINKER_ROOT="${THINKER_ROOT:-$(cd "$AUTO_CRC_ROOT/../.." && pwd)}"

PLATFORM="arcs"
MODEL_FILE=""
OUTPUT_FILE=""
FINAL_MODE=0

usage() {
    echo "Usage: $0 -p venus|arcs|venusa -m model.bin -o output_log.txt [--final] input0.bin [input1.bin ...]"
    exit 1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -p) PLATFORM="${2:-}"; shift 2 ;;
        -m) MODEL_FILE="${2:-}"; shift 2 ;;
        -o) OUTPUT_FILE="${2:-}"; shift 2 ;;
        --final) FINAL_MODE=1; shift ;;
        -h|--help) usage ;;
        *) break ;;
    esac
done

case "$PLATFORM" in
    venus|arcs|venusa) ;;
    *) echo "Error: unsupported platform: $PLATFORM" >&2; exit 1 ;;
esac
[ -n "$MODEL_FILE" ] || { echo "Error: -m MODEL required" >&2; usage; }
[ -n "$OUTPUT_FILE" ] || { echo "Error: -o OUTPUT required" >&2; usage; }
[ -f "$MODEL_FILE" ] || { echo "Error: model not found: $MODEL_FILE" >&2; exit 1; }
[ "$#" -gt 0 ] || { echo "Error: at least one input file required" >&2; usage; }

if [ "$FINAL_MODE" -eq 1 ]; then
    BIN_DIR="$THINKER_ROOT/${PLATFORM}-bin-final"
    BUILD_ARGS=(--final)
else
    BIN_DIR="$THINKER_ROOT/${PLATFORM}-bin"
    BUILD_ARGS=()
fi
RUNNER="$BIN_DIR/test_thinker"
LIB="$BIN_DIR/libthinker.so"

# Always rebuild the host runner and shared library.  The CRC instrumentation
# lives in libthinker.so (thinker_api.c, THINKER_RESULT_CRC_PRINT), and a stale
# library copied from the wrong path silently drops all crc32_calc output, so a
# presence-only check is not enough to guarantee a correct build.
bash "$SCRIPT_DIR/build_thinker_libs.sh" -p "$PLATFORM" "${BUILD_ARGS[@]}" || {
    echo "Error: failed to build host runner" >&2
    exit 1
}
[ -x "$RUNNER" ] || { echo "Error: runner not executable: $RUNNER" >&2; exit 1; }
[ -f "$LIB" ] || { echo "Error: library not found: $LIB" >&2; exit 1; }

for f in "$MODEL_FILE" "$@"; do
    [ -f "$f" ] || { echo "Error: input not found: $f" >&2; exit 1; }
done

mkdir -p "$(dirname "$OUTPUT_FILE")"
export LD_LIBRARY_PATH="$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "Running $RUNNER $MODEL_FILE $*"
"$RUNNER" "$MODEL_FILE" "$@" > "$OUTPUT_FILE" 2>&1
status=$?
if [ "$status" -ne 0 ] || grep -Eiq 'Failed to|not correct|size is too much|Error occurred|THINKER_RET_CHECK' "$OUTPUT_FILE"; then
    grep -Ei 'Failed to|not correct|size is too much|Error occurred|THINKER_RET_CHECK' "$OUTPUT_FILE" || true
    echo "Error: thinker run failed (exit=$status)" >&2
    exit 1
fi
crc_count=$(grep -Eic 'crc32_calc[[:space:]]*=' "$OUTPUT_FILE" || true)
[ "$crc_count" -gt 0 ] || {
    echo "Error: no CRC output" >&2
    exit 1
}
echo "thinker OK: $OUTPUT_FILE ($crc_count CRC values)"
exit 0
