#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
AUTO_CRC_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
# Default thinker repo: the tool lives at thinker/tools/tchipcheck.
THINKER_ROOT_DEFAULT=$(cd -- "$AUTO_CRC_ROOT/../.." && pwd)

usage() {
    cat <<EOF
Usage: $(basename "$0") [-p venus|arcs|venusa] [--thinker-root PATH] [--final]

Build the selected Thinker shared library (host-side simulation) and its
test runners, then install them into <thinker>/<platform>-bin (or
<platform>-bin-final with --final).

Fixed shared-library build parameters:
  -DTHINKER_TARGET_PLATFORM=<PLATFORM>
  -DTHINKER_RESULT_CRC_PRINT=ON (OFF with --final)
  -DTHINKER_RESULT_DUMP=OFF

Options:
  --thinker-root PATH  Thinker source directory; default: the thinker repo above tools/
  -p venus|arcs|venusa Platform (default: arcs)
  --final              Build CRC=OFF variant into <platform>-bin-final (final-output CRC only)
  -h, --help           Show help

Environment variables:
  BUILD_JOBS            Parallel jobs (default: 16)
EOF
}

THINKER_ROOT=""
PLATFORM="arcs"
FINAL_MODE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p) PLATFORM="${2:-}"; shift 2 ;;
        --thinker-root)
            [[ $# -ge 2 ]] || { printf 'Error: %s requires a path argument\n' "$1" >&2; exit 1; }
            THINKER_ROOT=$2
            shift 2
            ;;
        --final) FINAL_MODE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Error: unknown option: %s\n' "$1" >&2; usage >&2; exit 1 ;;
    esac
done

DYNAMIC_ROOT=${THINKER_ROOT:-${DYNAMIC_ROOT:-"$THINKER_ROOT_DEFAULT"}}
if [[ "$DYNAMIC_ROOT" != /* ]]; then
    DYNAMIC_ROOT="$THINKER_ROOT_DEFAULT/$DYNAMIC_ROOT"
fi
BUILD_JOBS=${BUILD_JOBS:-16}

case "$PLATFORM" in
    venus) PLATFORM_UPPER=VENUS ;;
    arcs) PLATFORM_UPPER=ARCS ;;
    venusa) PLATFORM_UPPER=VENUSA ;;
    *) printf 'Error: unsupported platform: %s\n' "$PLATFORM" >&2; exit 1 ;;
esac
CRC_PRINT="ON"
if [[ "$FINAL_MODE" -eq 1 ]]; then
    DYNAMIC_BUILD_DIR="$DYNAMIC_ROOT/build-$PLATFORM-final"
    BIN_DIR="$DYNAMIC_ROOT/$PLATFORM-bin-final"
    CRC_PRINT="OFF"
else
    DYNAMIC_BUILD_DIR="$DYNAMIC_ROOT/build-$PLATFORM"
    BIN_DIR="$DYNAMIC_ROOT/$PLATFORM-bin"
fi
DYNAMIC_LIBRARY="$BIN_DIR/libthinker.so"
TEST_RUNNER="$BIN_DIR/test_thinker"
TEST_DYNAMIC="$BIN_DIR/test_dynamic"
# The shared-library build emits the platform lib under executor/libs/<plat>/linux64
# (see executor/CMakeLists.txt THINKER_PLATFORM_LIB_DIR).  Prefer that fresh artifact;
# only fall back to the legacy executor/bin path for older layouts.  Picking a stale
# executor/bin/libthinker.so here silently drops the CRC instrumentation.
SOURCE_LIBRARY="$DYNAMIC_ROOT/executor/libs/$PLATFORM/linux64/libthinker.so"
[ -f "$SOURCE_LIBRARY" ] || SOURCE_LIBRARY="$DYNAMIC_ROOT/executor/bin/libthinker.so"
SOURCE_TEST_RUNNER="$DYNAMIC_ROOT/bin/test_thinker"
SOURCE_TEST_DYNAMIC="$DYNAMIC_ROOT/bin/test_dynamic"
OUTPUT_ROOT="${AUTO_TEST_TIME_OUTPUT_DIR:-$THINKER_ROOT_DEFAULT/output_chipcheck}"
LOG_DIR="$OUTPUT_ROOT/logs"
LOG_FILE="$LOG_DIR/build_thinker_${PLATFORM}_$(date '+%Y%m%d_%H%M%S').log"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }

require_dir() { [[ -d "$1" ]] || { log "Error: directory not found: $1"; exit 1; }; }
require_file() { [[ -f "$1" ]] || { log "Error: file not found: $1"; exit 1; }; }

log "Tool root: $AUTO_CRC_ROOT"
log "Thinker source: $DYNAMIC_ROOT"
log "Parallel jobs: $BUILD_JOBS"

require_dir "$DYNAMIC_ROOT"
require_file "$DYNAMIC_ROOT/CMakeLists.txt"
require_dir "$DYNAMIC_ROOT/executor"
command -v cmake >/dev/null 2>&1 || { log "Error: cmake not found"; exit 1; }

log "Building $PLATFORM Thinker shared library"
rm -rf "$DYNAMIC_BUILD_DIR"
cmake \
    -S "$DYNAMIC_ROOT" \
    -B "$DYNAMIC_BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Debug \
    -DTHINKER_SHARED_LIB=ON \
    -DTHINKER_TARGET_PLATFORM=$PLATFORM_UPPER \
    -DTHINKER_RESULT_CRC_PRINT=$CRC_PRINT \
    -DTHINKER_RESULT_DUMP=OFF
cmake --build "$DYNAMIC_BUILD_DIR" --parallel "$BUILD_JOBS"

mkdir -p "$BIN_DIR"
cp -f "$SOURCE_LIBRARY" "$DYNAMIC_LIBRARY"
cp -f "$SOURCE_TEST_RUNNER" "$TEST_RUNNER"
cp -f "$SOURCE_TEST_DYNAMIC" "$TEST_DYNAMIC"

log "Shared library: $DYNAMIC_LIBRARY"
log "Test runner: $TEST_RUNNER"
log "Dynamic runner: $TEST_DYNAMIC"
log "Completed"
