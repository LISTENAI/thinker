#!/usr/bin/env bash
# Build the VENUS CP firmware (venus_cp.bin) from the scanpen-dsp application
# and the CP SDK, linking the checkout-built libthinker_log.a.
#
# Usage:
#   build_cp.sh [--force] [--out venus_cp.bin]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lib.sh"

FORCE=0
OUT_CP="${VENUS_BUILD_ROOT}/venus_cp.bin"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --force) FORCE=1; shift ;;
        --out) OUT_CP="${2:?path required}"; shift 2 ;;
        *) fail "unknown option: $1" ;;
    esac
done

LIB="$VENUS_BUILD_ROOT/libthinker/libthinker_log.a"
require_file "$LIB"
require_dir "$VENUS_DSP_ROOT"
require_dir "$VENUS_CP_SDK"
require_exec cmake
require_exec ninja
if ! "$CP_PYTHON" -c "import yaml" 2>/dev/null; then
    fail "CP_PYTHON ($CP_PYTHON) 缺少 PyYAML，请安装：$CP_PYTHON -m pip install pyyaml"
fi
log "CP Python: $CP_PYTHON"

CP_BUILD_DIR="$VENUS_BUILD_ROOT/cp_build"
CP_STAMP="$CP_BUILD_DIR/.libstamp"

# Rebuild whenever the linked libthinker_log.a changes.
LIB_SIG="$(stat -c '%s:%Y' "$LIB")"
if [ "$FORCE" -ne 1 ] && [ -f "$OUT_CP" ] && [ "$(cat "$CP_STAMP" 2>/dev/null || true)" = "$LIB_SIG" ]; then
    log "venus_cp.bin already built, skipping (use --force to rebuild): $OUT_CP"
    exit 0
fi

export SDK_PATH="$VENUS_CP_SDK"
export XT_DEVTOOLS

log "Configuring CP build (board=$VENUS_CP_BOARD, overlay=$VENUS_CP_OVERLAY)"
# Pristine configure so a changed libthinker_log.a is picked up unconditionally.
rm -rf "$CP_BUILD_DIR"
cmake -G Ninja \
    -DBOARD="$VENUS_CP_BOARD" \
    -DOVERLAY_CONFIG="$VENUS_CP_OVERLAY" \
    -DVENUS_THINKER_LIB="$LIB" \
    -DTHINKER_C_API_INCLUDE="$EXECUTOR_ROOT/c_api" \
    -DCMAKE_BUILD_TYPE=Debug \
    -B "$CP_BUILD_DIR" \
    -S "$VENUS_DSP_ROOT"

log "Building CP firmware"
cmake --build "$CP_BUILD_DIR" -j"$(nproc)"

CP_FIRMWARE="$CP_BUILD_DIR/venus_cp.bin"
require_file "$CP_FIRMWARE"
mkdir -p "$(dirname "$OUT_CP")"
cp -f "$CP_FIRMWARE" "$OUT_CP"
printf '%s' "$LIB_SIG" > "$CP_STAMP"
log "OK: $(stat -c '%s bytes, %n' "$OUT_CP")"
