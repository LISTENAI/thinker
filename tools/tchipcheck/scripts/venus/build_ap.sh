#!/usr/bin/env bash
# Build the VENUS AP firmware (zephyr.bin) with the packed model.bin.
#
# The thinker_infer app source (tools/tchipcheck/src_venus/thinker_infer) is
# staged into an AP workspace under output_chipcheck; the current model.bin and
# venus_cp.bin are placed into its resources. The model is packed at the
# 0x300000 flash partition; the input data is NOT packed (it is burned
# separately at 0x00F00000 by burn.sh).
#
# Usage:
#   build_ap.sh --model model.bin --input-size N --input-count C \
#               --input-sizes S1,S2,... [--dynamic-shape 0|1] \
#               [--input-dtypes D] [--input-ndims N] [--input-shapes S] \
#               [--force] [--out firmware.bin]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lib.sh"

MODEL=""
INPUT_SIZE=0
INPUT_COUNT=0
INPUT_SIZES=""
DYNAMIC_SHAPE=0
INPUT_DTYPES=0
INPUT_NDIMS=0
INPUT_SHAPES=0
FORCE=0
OUT_FIRMWARE="$VENUS_BUILD_ROOT/test_thinker.bin"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --model) MODEL="${2:?path required}"; shift 2 ;;
        --input-size) INPUT_SIZE="${2:?value required}"; shift 2 ;;
        --input-count) INPUT_COUNT="${2:?value required}"; shift 2 ;;
        --input-sizes) INPUT_SIZES="${2:?value required}"; shift 2 ;;
        --dynamic-shape) DYNAMIC_SHAPE="${2:?value required}"; shift 2 ;;
        --input-dtypes) INPUT_DTYPES="${2:?value required}"; shift 2 ;;
        --input-ndims) INPUT_NDIMS="${2:?value required}"; shift 2 ;;
        --input-shapes) INPUT_SHAPES="${2:?value required}"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --out) OUT_FIRMWARE="${2:?path required}"; shift 2 ;;
        *) fail "unknown option: $1" ;;
    esac
done

[ -n "$MODEL" ] || fail "--model is required"
[ "$INPUT_COUNT" -gt 0 ] || fail "--input-count must be positive"

CP_FIRMWARE="$VENUS_BUILD_ROOT/venus_cp.bin"
require_file "$CP_FIRMWARE"

# --- Toolchain (borrow binaries from lisa; overridable) ---
LISA_BASE="${LISA_BASE:-$HOME/.listenai/lisa}"
LISA_ZEPHYR_BASE="${LISA_ZEPHYR_BASE:-$HOME/.listenai/lisa-zephyr}"
CMAKE_BIN="${CMAKE_BIN:-$LISA_BASE/lib/node_modules/@lisa-plugin/zephyr/node_modules/@binary/cmake/binary/bin/cmake}"
NINJA_BIN="${NINJA_BIN:-$LISA_BASE/lib/node_modules/@lisa-plugin/zephyr/node_modules/@binary/ninja/binary/ninja}"
PYTHON_BIN="${PYTHON_BIN:-$LISA_ZEPHYR_BASE/venv/bin/python}"
ZEPHYR_SDK_INSTALL_DIR="${ZEPHYR_SDK_INSTALL_DIR:-$LISA_ZEPHYR_BASE/packages/node_modules/@binary/zephyr-sdk-0.16.1/binary}"
for f in "$CMAKE_BIN" "$NINJA_BIN" "$PYTHON_BIN"; do
    [ -x "$f" ] || fail "AP 工具缺失: $f"
done
[ -d "$ZEPHYR_SDK_INSTALL_DIR" ] || fail "zephyr-sdk 缺失: $ZEPHYR_SDK_INSTALL_DIR"

export ZEPHYR_BASE="$VENUS_AP_SDK/zephyr"
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
export PATH="$PYTHON_BIN:$PATH"

# --- Module list (replaces the west manifest) ---
ZEPHYR_MODULES="$VENUS_AP_SDK/csk"
ZEPHYR_MODULES="$ZEPHYR_MODULES;$VENUS_AP_SDK/modules/hal/listenai/csk6_cm33"
ZEPHYR_MODULES="$ZEPHYR_MODULES;$VENUS_AP_SDK/modules/hal/cmsis"
ZEPHYR_MODULES="$ZEPHYR_MODULES;$VENUS_AP_SDK/modules/lib/lsf"
ZEPHYR_MODULES="$ZEPHYR_MODULES;$VENUS_AP_SDK/modules/lib/lsf-for-zephyr"
ZEPHYR_MODULES="$ZEPHYR_MODULES;$VENUS_AP_SDK/modules/lib/urpc"
ZEPHYR_MODULES="$ZEPHYR_MODULES;$VENUS_AP_SDK/modules/lib/freertos_shims"

AP_WORKSPACE="$VENUS_BUILD_ROOT/ap_workspace"
AP_APP="$AP_WORKSPACE/thinker_infer"
AP_BUILD_DIR="$VENUS_BUILD_ROOT/ap_build"
AP_FIRMWARE="$AP_BUILD_DIR/zephyr/zephyr.bin"

require_file "$MODEL"
require_dir "$VENUS_APP_SOURCE"
require_dir "$VENUS_AP_APP_TEMPLATE"
require_dir "$VENUS_AP_SDK"
require_dir "$VENUS_AP_COMPONENTS"

# Stage a clean app workspace: the AP app template (from deps/venus/ap_app)
# plus the thinker_infer sources (from src_venus), then inject the current
# model + CP firmware.
#
# The firmware is rebuilt on every invocation: the model is embedded via
# generate_inc_file_for_target(), whose dependency tracking makes ninja
# rebuild only the model resource object and relink when model.bin changes,
# so this remains an incremental build. Do not cache on model metadata here:
# a manual cache key once collided on equal-size model files and silently
# burned a firmware embedding the previous case's model.
log "Staging AP workspace: $AP_WORKSPACE"
rm -rf "$AP_WORKSPACE"
mkdir -p "$AP_WORKSPACE"
rsync -a "$VENUS_AP_APP_TEMPLATE/" "$AP_APP/"
mkdir -p "$AP_APP/src"
cp -f "$VENUS_APP_SOURCE/main.c" "$AP_APP/src/main.c"
cp -f "$VENUS_APP_SOURCE/thinker_infer.c" "$AP_APP/src/thinker_infer.c"
cp -f "$VENUS_APP_SOURCE/thinker_infer.h" "$AP_APP/src/thinker_infer.h"
mkdir -p "$AP_APP/resources/images"
cp -f "$MODEL" "$AP_APP/resources/images/model.bin"
cp -f "$CP_FIRMWARE" "$AP_APP/resources/venus_cp.bin"

log "Building AP firmware: input_size=$INPUT_SIZE count=$INPUT_COUNT sizes=$INPUT_SIZES dynamic=$DYNAMIC_SHAPE"
EXTRA_DEFS=(
    "-DTHINKER_INPUT_SIZE=$INPUT_SIZE"
    "-DTHINKER_INPUT_COUNT=$INPUT_COUNT"
    "-DTHINKER_INPUT_SIZES=$INPUT_SIZES"
    "-DTHINKER_DYNAMIC_SHAPE=$DYNAMIC_SHAPE"
    "-DTHINKER_INPUT_DTYPES=$INPUT_DTYPES"
    "-DTHINKER_INPUT_NDIMS=$INPUT_NDIMS"
    "-DTHINKER_INPUT_SHAPES=$INPUT_SHAPES"
)

"$CMAKE_BIN" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA_BIN" \
    -DPYTHON_PREFER="$PYTHON_BIN" \
    -DVENUS_AP_DEPS="$DEPS_ROOT" \
    -DBOARD="$VENUS_AP_BOARD" \
    -DZEPHYR_SDK_INSTALL_DIR="$ZEPHYR_SDK_INSTALL_DIR" \
    -DZEPHYR_MODULES="$ZEPHYR_MODULES" \
    "${EXTRA_DEFS[@]}" \
    -B "$AP_BUILD_DIR" \
    -S "$AP_APP"

# The app must be configured with the requested input metadata; otherwise the
# firmware is built with the CMake defaults and the input copy overflows.
ACTUAL_INPUT_SIZE="$(grep -E '^THINKER_INPUT_SIZE:' "$AP_BUILD_DIR/CMakeCache.txt" | cut -d= -f2)"
[ "$ACTUAL_INPUT_SIZE" = "$INPUT_SIZE" ] \
    || fail "THINKER_INPUT_SIZE mismatch in build cache: got $ACTUAL_INPUT_SIZE, want $INPUT_SIZE"

"$CMAKE_BIN" --build "$AP_BUILD_DIR"

require_file "$AP_FIRMWARE"
mkdir -p "$(dirname "$OUT_FIRMWARE")"
cp -f "$AP_FIRMWARE" "$OUT_FIRMWARE"
log "OK: $(stat -c '%s bytes, %n' "$OUT_FIRMWARE")"
