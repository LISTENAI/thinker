#!/usr/bin/env bash
# Build the bare-metal test_thinker CRC firmware for arcs or venusa.
# Venus delegates to a board-specific SDK adapter under deps/venus.
#
# Usage:
#   build_firmware.sh -p venus|arcs|venusa MODEL_ADDR MODEL_SIZE --input INPUT_ADDR INPUT_SIZE
#                      [--crc on|off] [--profile on|off]
#
# Inputs are packed as one contiguous 16-byte-aligned block; the firmware
# derives per-input offsets from the runtime input metadata.
#
# Produces output_chipcheck/build/<platform>/test_thinker.bin (with the
# platform image header applied).
#
# All chip support (bsp, drivers, NPU math libs) comes from the parent repo:
#   - libthinker.a is built from executor sources (needs THINKER_RESULT_CRC_PRINT)
#   - libbsp/libdrv/libluna/... come prebuilt from executor/libs/<chip>/chip

set -euo pipefail

TOPDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$TOPDIR/src"
THINKER_ROOT="$(cd "$TOPDIR/../.." && pwd)"
EXECUTOR_ROOT="$THINKER_ROOT/executor"
PLATFORM="arcs"
CRC_PRINT="on"
PROFILE_PRINT="off"
while [ $# -gt 0 ]; do
    case "$1" in
        -p) PLATFORM="${2:?platform required}"; shift 2 ;;
        --crc) CRC_PRINT="${2:?on|off required}"; shift 2 ;;
        --profile) PROFILE_PRINT="${2:?on|off required}"; shift 2 ;;
        *) break ;;
    esac
done
case "$CRC_PRINT" in
    on|off) ;;
    *) printf 'error: --crc must be on or off\n' >&2; exit 1 ;;
esac
case "$PROFILE_PRINT" in
    on|off) ;;
    *) printf 'error: --profile must be on or off\n' >&2; exit 1 ;;
esac

case "$PLATFORM" in
    venus)
        # VENUS uses the AP+CP pipeline under scripts/venus (invoked directly by
        # checker.py check_venus), not this bare-metal addr/size contract.
        printf 'error: VENUS uses scripts/venus (see checker.py check_venus); run the tchipchecker entry point\n' >&2
        exit 1
        ;;
    arcs|venusa) ;;
    *) printf 'error: unsupported platform: %s (expected venus, arcs or venusa)\n' "$PLATFORM" >&2; exit 1 ;;
esac

if [ -z "$NUCLEI_TOOLCHAIN_PATH" ]; then
    printf 'error: NUCLEI_TOOLCHAIN_PATH is not set; please set it to your RISC-V toolchain directory\n' >&2
    exit 1
fi
TOOLCHAIN_DIR="$NUCLEI_TOOLCHAIN_PATH"
CROSS="$TOOLCHAIN_DIR/bin/riscv64-unknown-elf-"
if [ ! -x "${CROSS}gcc" ]; then
    printf 'error: RISC-V toolchain not found: %s\n' "${CROSS}gcc" >&2
    exit 1
fi

MODEL_ADDR=${1:?model address required (e.g. 0x30300000)}
MODEL_SIZE=${2:?model size required (bytes)}
shift 2

EXTRA_CFLAGS=(
    "-DCONFIG_TEST_THINKER_MODEL_ADDR=$MODEL_ADDR"
    "-DCONFIG_TEST_THINKER_MODEL_SIZE=$MODEL_SIZE"
)

INPUT_ADDR=""
INPUT_SIZE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --input)
            INPUT_ADDR="$2"
            INPUT_SIZE="$3"
            shift 3
            ;;
        *)
            printf 'error: unknown argument: %s\n' "$1" >&2
            exit 1
            ;;
    esac
done
[ -n "$INPUT_ADDR" ] || { printf 'error: --input ADDR SIZE required\n' >&2; exit 1; }
EXTRA_CFLAGS+=(
    "-DCONFIG_TEST_THINKER_INPUT_ADDR=$INPUT_ADDR"
    "-DCONFIG_TEST_THINKER_INPUT_SIZE=$INPUT_SIZE"
    "-I" "$EXECUTOR_ROOT/c_api"
)

export NUCLEI_TOOLCHAIN_PATH="$TOOLCHAIN_DIR"

# All generated files land under <thinker>/output_chipcheck/build/<platform>.
OUTPUT_ROOT="${AUTO_TEST_TIME_OUTPUT_DIR:-$THINKER_ROOT/output_chipcheck}"
LIBOUT="$OUTPUT_ROOT/build/$PLATFORM/lib"
OUTDIR="$OUTPUT_ROOT/build/$PLATFORM"
mkdir -p "$LIBOUT" "$OUTDIR"

DEPS_ROOT="$THINKER_ROOT/deps/$PLATFORM"
CHIP_LIBS="$EXECUTOR_ROOT/libs/$PLATFORM/chip"
BUILD_CONFIG="$DEPS_ROOT/chipcheck_build.env"
[ -f "$BUILD_CONFIG" ] || { printf 'error: build configuration not found: %s\n' "$BUILD_CONFIG" >&2; exit 1; }
# Target-specific flags, link libraries, and include paths live in deps/<platform>.
source "$BUILD_CONFIG"

if [ "$CRC_PRINT" = "off" ]; then
    # chipcheck_build.env hardcodes -DTHINKER_RESULT_CRC_PRINT; drop it so only
    # the make-time switch below controls the macro.
    filtered=()
    for flag in "${CFLAGS[@]}"; do
        [ "$flag" = "-DTHINKER_RESULT_CRC_PRINT" ] || filtered+=("$flag")
    done
    CFLAGS=("${filtered[@]}")
    CRC_PRINT_FLAG=OFF
else
    CRC_PRINT_FLAG=ON
fi

if [ "$PROFILE_PRINT" = "on" ]; then
    PROFILE_PRINT_FLAG=ON
else
    PROFILE_PRINT_FLAG=OFF
fi

if [ "$PLATFORM" = "arcs" ]; then
    # Stage the closed-source NPU prebuilt libs and libthinker.a build output
    # next to each other. libthinker.a is built from executor sources below;
    # libbsp.a is built from deps/arcs bsp sources (which carry the
    # dcache-flush fix); the remaining libs come prebuilt.
    for lib in "${CHIP_LIB_NAMES[@]}"; do
        cp -f "$CHIP_LIBS/$lib" "$LIBOUT/" || {
            printf 'error: missing prebuilt library: %s\n' "$CHIP_LIBS/$lib" >&2
            exit 1
        }
    done

    # Build libthinker.a from executor sources with CRC printing enabled.
    # make does not track macro changes: force a clean rebuild of libthinker
    # so THINKER_RESULT_CRC_PRINT on/off takes effect (stale CRC=ON objects
    # otherwise make --time runs ~100x slower).
    rm -rf "$LIBOUT/libthinker"
    make -C "$EXECUTOR_ROOT" \
        TOPDIR="$DEPS_ROOT" \
        LIBOUT="$LIBOUT" \
        TGTOUT="$OUTDIR" \
        CHIP=$MAKE_CHIP \
        TGT=test_thinker \
        IC_BOARD=1 \
        CONFIG_EXT_RAM=1 \
        "${MAKE_FLAGS[@]}" \
        THINKER_TARGET_PLATFORM=$MAKE_PLATFORM \
        THINKER_RESULT_CRC_PRINT=$CRC_PRINT_FLAG \
        THINKER_PROFILE=$PROFILE_PRINT_FLAG \
        THINKER_USE_MOSS=0 \
        libs

    # Build libbsp.a from deps/arcs bsp sources (system_RISCVN300.c carries the
    # dcache-flush fix; rv32_backtrace.c is excluded as it is unused here).
    BSP_OBJS=()
    for src in "${BSP_SOURCES[@]}"; do
        obj="$LIBOUT/libbsp/${src%.c}.o"
        obj="${obj%.S}.o"
        mkdir -p "$(dirname "$obj")"
        "${CROSS}gcc" -c "${CFLAGS[@]}" "${INCLUDES[@]}" -std=gnu11 \
            "$DEPS_ROOT/bsp/$src" -o "$obj"
        BSP_OBJS+=("$obj")
    done
    "${CROSS}ar" rcs "$LIBOUT/libbsp.a" "${BSP_OBJS[@]}"

    # Build libdrv.a from deps/arcs driver sources with its board PSRAM size.
    DRV_OBJS=()
    for src in "${DRIVER_SOURCES[@]}"; do
        obj="$LIBOUT/libdrv/${src%.c}.o"
        mkdir -p "$(dirname "$obj")"
        drv_flags=("${CFLAGS[@]}")
        if [ "$src" = "system/PSRAMManager.c" ]; then
            drv_flags+=("-DPSRAM_MEM_SIZE=$PSRAM_MEM_SIZE")
        fi
        "${CROSS}gcc" -c "${drv_flags[@]}" "${INCLUDES[@]}" -std=gnu11 \
            "$DEPS_ROOT/driver/$src" -o "$obj"
        DRV_OBJS+=("$obj")
    done
    "${CROSS}ar" rcs "$LIBOUT/libdrv.a" "${DRV_OBJS[@]}"

else
    # Stage the closed-source NPU prebuilt libs. libthinker.a is built from
    # executor sources below; the rest come prebuilt.
    for lib in "${CHIP_LIB_NAMES[@]}"; do
        cp -f "$CHIP_LIBS/$lib" "$LIBOUT/" || {
            printf 'error: missing prebuilt library: %s\n' "$CHIP_LIBS/$lib" >&2
            exit 1
        }
    done

    # Build libthinker.a from executor sources with CRC printing enabled.
    # make does not track macro changes: force a clean rebuild of libthinker
    # so THINKER_RESULT_CRC_PRINT on/off takes effect.
    rm -rf "$LIBOUT/libthinker"
    make -C "$EXECUTOR_ROOT" \
        TOPDIR="$DEPS_ROOT" \
        LIBOUT="$LIBOUT" \
        TGTOUT="$OUTDIR" \
        CHIP=$MAKE_CHIP \
        TGT=test_thinker \
        IC_BOARD=1 \
        CONFIG_EXT_RAM=1 \
        "${MAKE_FLAGS[@]}" \
        THINKER_TARGET_PLATFORM=$MAKE_PLATFORM \
        THINKER_RESULT_CRC_PRINT=$CRC_PRINT_FLAG \
        THINKER_PROFILE=$PROFILE_PRINT_FLAG \
        THINKER_USE_MOSS=0 \
        libs

fi

# Preprocess the linker script (fills CONFIG_* macros) then compile + link.
"${CROSS}cpp" -E -P -undef "$SRC_DIR/flash.ld" \
    "${INCLUDES[@]}" "${EXTRA_CFLAGS[@]}" "${CFLAGS[@]}" "${LD_EXTRA_FLAGS[@]}" \
    -o "$LIBOUT/$LD_NAME"

APP_OBJS=()
for src in test_thinker.c main.c; do
    obj="$LIBOUT/test_thinker/${src%.c}.o"
    mkdir -p "$(dirname "$obj")"
    "${CROSS}gcc" -c "${CFLAGS[@]}" "${INCLUDES[@]}" "${EXTRA_CFLAGS[@]}" \
        -std=gnu11 "$SRC_DIR/$src" -o "$obj"
    APP_OBJS+=("$obj")
done

"${CROSS}gcc" "${CORE_FLAGS[@]}" -static -Wl,-gc-sections -nostartfiles \
    -Wl,--start-group -Wl,--end-group "${LINK_EXTRA_FLAGS[@]}" \
    -T "$LIBOUT/$LD_NAME" -o "$OUTDIR/test_thinker" "${APP_OBJS[@]}" \
    -L "$LIBOUT" \
    -Wl,--start-group $LINK_LIBS -Wl,--end-group

"${CROSS}nm" -n -l -C "$OUTDIR/test_thinker" > "$OUTDIR/test_thinker.symbol"
"${CROSS}readelf" -a "$OUTDIR/test_thinker" > "$OUTDIR/test_thinker.readelf"
"${CROSS}objcopy" -S -O binary "$OUTDIR/test_thinker" "$OUTDIR/test_thinker.bin"
"${CROSS}objdump" -S "$OUTDIR/test_thinker" > "$OUTDIR/test_thinker.dis"
"${CROSS}size" "$OUTDIR/test_thinker"

# Apply the platform image header (boot ROM requires it).
bash "$MKHDR" "$OUTDIR/test_thinker.bin"

printf 'firmware: %s\n' "$OUTDIR/test_thinker.bin"
