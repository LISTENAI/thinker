#!/usr/bin/env bash
# Build libthinker_log.a for the VENUS CP from the checkout's executor sources.
#
# Unlike ARCS/VenusA, VENUS compiles the executor with the Xtensa HIFI4
# toolchain (xt-clang). Objects are built out-of-tree under
# output_chipcheck/build/venus/libthinker/ so the executor tree stays clean;
# the archive is staged into the CP SDK via -DVENUS_THINKER_LIB at CP build time.
#
# Usage:
#   build_libthinker.sh [--crc on|off] [--profile on|off] [--force]
#
#   --crc on       add -DTHINKER_RESULT_CRC_PRINT (default)
#   --crc off      time-only build (no crc32_calc output)
#   --profile on   add -DTHINKER_PROFILE (per-operator timing prints)
#   --profile off  no per-operator timing prints (default)
#   --force        rebuild even if libthinker_log.a already exists

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lib.sh"

CRC_PRINT="on"
PROFILE_PRINT="off"
FORCE=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --crc) CRC_PRINT="${2:?on|off required}"; shift 2 ;;
        --profile) PROFILE_PRINT="${2:?on|off required}"; shift 2 ;;
        --force) FORCE=1; shift ;;
        *) fail "unknown option: $1" ;;
    esac
done
case "$CRC_PRINT" in
    on) CRC_FLAG=ON ;;
    off) CRC_FLAG=OFF ;;
    *) fail "--crc must be on or off" ;;
esac
case "$PROFILE_PRINT" in
    on) PROFILE_FLAG=ON ;;
    off) PROFILE_FLAG=OFF ;;
    *) fail "--profile must be on or off" ;;
esac

LIBOUT="$VENUS_BUILD_ROOT/libthinker"
OBJDIR="$LIBOUT/obj"
LIB="$LIBOUT/libthinker_log.a"
STAMP="$LIBOUT/.crc"

if [ "$FORCE" -ne 1 ] && [ -f "$LIB" ] && [ "$(cat "$STAMP" 2>/dev/null || true)" = "$CRC_FLAG-$PROFILE_FLAG" ]; then
    log "libthinker_log.a already present (crc=$CRC_FLAG profile=$PROFILE_FLAG), skipping rebuild (use --force to rebuild): $LIB"
    exit 0
fi

require_dir "$EXECUTOR_ROOT"

XTENSA_TOOLS="$XT_DEVTOOLS/${XTENSA_RI}-linux/XtensaTools/bin"
XTENSA_SYSTEM="$XT_DEVTOOLS/${XTENSA_RI}-linux/${XTENSA_CORE}/config"
require_exec "$XTENSA_TOOLS/xt-clang"
require_dir "$XTENSA_SYSTEM"

export PATH="$XTENSA_TOOLS:$PATH"
export XTENSAD_LICENSE_FILE=${XTENSAD_LICENSE_FILE:-36602@172.30.96.53}

# Same source set and flags as the venus_thinker reference build.
readarray -t SOURCES < <(
    ls "$EXECUTOR_ROOT"/core/*.c \
       "$EXECUTOR_ROOT"/core/comm/*.c \
       "$EXECUTOR_ROOT"/core/ops/*.c \
       "$EXECUTOR_ROOT"/core/shape_infer/*.c \
       "$EXECUTOR_ROOT/c_api/thinker_api.c" 2>/dev/null
)
[ "${#SOURCES[@]}" -gt 0 ] || fail "no executor sources found"

CFLAGS=(
    -I "$EXECUTOR_ROOT/include"
    -I "$EXECUTOR_ROOT/include/thinker"
    -I "$EXECUTOR_ROOT/c_api"
    -I "$EXECUTOR_ROOT/core"
    -I "$EXECUTOR_ROOT/core/comm"
    -I "$EXECUTOR_ROOT/core/ops"
    -I "$EXECUTOR_ROOT/core/ops/venus"
    -I "$EXECUTOR_ROOT/core/ops/venus/luna"
    -I "$EXECUTOR_ROOT/core/ops/venus/nnblas"
    -I "$EXECUTOR_ROOT/core/ops/venus/hifi"
    -I "$EXECUTOR_ROOT"
    -DTHINKER_USE_VENUS
    -DTHINKER_TARGET_PLATFORM=1
    -DTHINKER_USE_MOSS=0
    -DMASK_SIM_TYPEDEF
    -DXOS_USED
    -DIC_BOARD=1
    -DPLATFORM_CP
    "--xtensa-system=$XTENSA_SYSTEM"
    "--xtensa-core=$XTENSA_CORE"
    -Os -g
    -Wall -Wno-format -Wno-unused -Wno-comment
    -MMD -ffunction-sections -fdata-sections
    -mno-coproc -mlongcalls -mno-l32r-flix
)
if [ "$CRC_FLAG" = "ON" ]; then
    CFLAGS+=(-DTHINKER_RESULT_CRC_PRINT=1)
fi
if [ "$PROFILE_FLAG" = "ON" ]; then
    CFLAGS+=(-DTHINKER_PROFILE)
fi

log "Building libthinker.a (THINKER_RESULT_CRC_PRINT=$CRC_FLAG THINKER_PROFILE=$PROFILE_FLAG, ${#SOURCES[@]} sources)"
rm -rf "$OBJDIR"
mkdir -p "$OBJDIR" "$(dirname "$LIB")"
OBJS=()
for src in "${SOURCES[@]}"; do
    rel="${src#"$EXECUTOR_ROOT"/}"
    obj="$OBJDIR/${rel%.c}.o"
    mkdir -p "$(dirname "$obj")"
    "$XTENSA_TOOLS/xt-clang" -c "${CFLAGS[@]}" -std=c11 "$src" -o "$obj"
    OBJS+=("$obj")
done
"$XTENSA_TOOLS/xt-ar" rcs "$LIB" "${OBJS[@]}"
printf '%s-%s' "$CRC_FLAG" "$PROFILE_FLAG" > "$STAMP"

log "OK: $(stat -c '%s bytes, %n' "$LIB")"
