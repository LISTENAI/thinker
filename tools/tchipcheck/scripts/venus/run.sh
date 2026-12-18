#!/usr/bin/env bash
# Full VENUS chipcheck pipeline: parse a packed model.bin, generate inputs,
# build libthinker.a -> CP firmware -> AP firmware, burn to the chip, capture
# the CP log, run the host simulation, and compare crc32_calc values.
#
# Usage:
#   run.sh -m model.bin [-b burn_port] [-l log_port] [-t seconds]
#          [--seed N] [--time] [--profile] [--skip-build]
#
# The model must be a VENUS-tagged (reserved==0) thinker10 model.bin.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lib.sh"

MODEL=""
CAPTURE_SECONDS=15
SEED=""
TIME_ONLY=0
FINAL_ONLY=0
PROFILE_ONLY=0
SKIP_BUILD=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        -m|--model) MODEL="${2:?path required}"; shift 2 ;;
        -b|--burn-port) BURN_PORT="${2:?port required}"; shift 2 ;;
        -l|--log-port) LOG_PORT="${2:?port required}"; shift 2 ;;
        -t|--timeout) CAPTURE_SECONDS="${2:?seconds required}"; shift 2 ;;
        --seed) SEED="${2:?value required}"; shift 2 ;;
        --time) TIME_ONLY=1; shift ;;
        --final) FINAL_ONLY=1; shift ;;
        --profile) PROFILE_ONLY=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        -h|--help) echo "Usage: $0 -m model.bin [-b burn_port] [-l log_port] [-t secs] [--seed N] [--time] [--final] [--profile] [--skip-build]"; exit 0 ;;
        *) fail "unknown option: $1" ;;
    esac
done

[ -n "$MODEL" ] || fail "-m model.bin is required"
MODEL="$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")"
require_file "$MODEL"

NAME="$(basename "$MODEL" .bin)"
if [ "$NAME" = "model" ]; then
    NAME="$(basename "$(dirname "$MODEL")")"
fi
CASE_DIR="$OUT_ROOT/$NAME"
INPUTS_DIR="$CASE_DIR/inputs"
LOGS_DIR="$CASE_DIR/logs"
CHIP_LOG="$CASE_DIR/chip_output_log/$NAME.txt"
THINKER_LOG="$CASE_DIR/simulation_output_log/$NAME.txt"
FIRMWARE="$VENUS_BUILD_ROOT/test_thinker.bin"
mkdir -p "$INPUTS_DIR" "$LOGS_DIR" "$(dirname "$CHIP_LOG")" "$(dirname "$THINKER_LOG")"

require_file "$CHIPCHECK_SCRIPTS/parse_model_bin.py"
require_file "$CHIPCHECK_SCRIPTS/generate_inputs_from_bin.py"
require_file "$CHIPCHECK_SCRIPTS/thinker.sh"

# 1. Parse the model and generate inputs.
log "Parsing model"
"$HOST_PYTHON" "$CHIPCHECK_SCRIPTS/parse_model_bin.py" "$MODEL" > "$LOGS_DIR/parse.json"

log "Generating inputs"
GEN_ARGS=("$HOST_PYTHON" "$CHIPCHECK_SCRIPTS/generate_inputs_from_bin.py" "$MODEL" --outdir "$INPUTS_DIR")
[ -n "$SEED" ] && GEN_ARGS+=(--seed "$SEED")
GEN_OUT="$("${GEN_ARGS[@]}" 2>&1)" || fail "input generation failed: $GEN_OUT"
printf '%s\n' "$GEN_OUT" > "$LOGS_DIR/generate.log"

mapfile -t INPUT_NAMES < <(printf '%s\n' "$GEN_OUT" | awk -F'\t' '{print $1}' | grep -v '^$')
[ "${#INPUT_NAMES[@]}" -gt 0 ] || fail "no inputs generated"

INPUT_BIN="$CASE_DIR/input_venus.bin"
: > "$INPUT_BIN"
INPUT_SIZES=()
INPUT_FILES=()
for name in "${INPUT_NAMES[@]}"; do
    f="$INPUTS_DIR/${name}.bin"
    require_file "$f"
    INPUT_FILES+=("$f")
    cat "$f" >> "$INPUT_BIN"
    INPUT_SIZES+=("$(stat -c %s "$f")")
done
TOTAL_INPUT="$(stat -c %s "$INPUT_BIN")"
INPUT_CSV="$(IFS=,; echo "${INPUT_SIZES[*]}")"

# 2. Build libthinker.a -> CP -> AP.
CRC_FLAG="on"
if [ "$TIME_ONLY" -eq 1 ] || [ "$FINAL_ONLY" -eq 1 ]; then
    CRC_FLAG="off"
fi

if [ "$SKIP_BUILD" -ne 1 ]; then
    BUILD_FORCE=(--force)

    PROFILE_FLAG="off"
    [ "$PROFILE_ONLY" -eq 1 ] && PROFILE_FLAG="on"
    bash "$SCRIPT_DIR/build_libthinker.sh" --crc "$CRC_FLAG" --profile "$PROFILE_FLAG" "${BUILD_FORCE[@]}"
    bash "$SCRIPT_DIR/build_cp.sh" "${BUILD_FORCE[@]}"
    bash "$SCRIPT_DIR/build_ap.sh" \
        --model "$MODEL" \
        --input-size "$TOTAL_INPUT" \
        --input-count "${#INPUT_FILES[@]}" \
        --input-sizes "$INPUT_CSV" \
        --out "$FIRMWARE" \
        "${BUILD_FORCE[@]}"
else
    [ -f "$FIRMWARE" ] || fail "--skip-build given but firmware missing: $FIRMWARE"
fi
require_file "$FIRMWARE"

# 3. Burn and capture the chip log.
log "Burning and capturing chip log"
bash "$SCRIPT_DIR/burn.sh" -i "$FIRMWARE" --input "$INPUT_BIN" \
    -b "$BURN_PORT" -l "$LOG_PORT" -t "$CAPTURE_SECONDS" -o "$CHIP_LOG"

# 4. Report inference time (--time and --final modes).
if [ "$TIME_ONLY" -eq 1 ] || [ "$FINAL_ONLY" -eq 1 ]; then
    TIMES="$(grep -Eio 'tForward cost: *[0-9.]+ *ms' "$CHIP_LOG" | grep -Eio '[0-9.]+' | sort -n | tail -1 || true)"
    if [ -n "$TIMES" ]; then
        log "PASS $NAME: inference time = $TIMES ms"
    else
        fail "no inference time found in $CHIP_LOG"
    fi
fi

if [ "$TIME_ONLY" -eq 1 ]; then
    exit 0
fi

# 5. Host simulation.
log "Running host simulation"
SIM_ARGS=(-p venus -m "$MODEL" -o "$THINKER_LOG")
if [ "$FINAL_ONLY" -eq 1 ]; then
    SIM_ARGS+=(--final)
fi
bash "$CHIPCHECK_SCRIPTS/thinker.sh" "${SIM_ARGS[@]}" \
    "${INPUT_FILES[@]}" > "$LOGS_DIR/thinker.log" 2>&1 \
    || fail "host simulation failed; see $LOGS_DIR/thinker.log"

# 6. Compare CRCs (full mode only; --final mode lets the caller compare the
#    final outputs so a mismatch is reported rather than aborting the run).
if [ "$FINAL_ONLY" -ne 1 ]; then
    log "Comparing chip vs host CRC"
    "$HOST_PYTHON" "$SCRIPT_DIR/compare.py" "$CHIP_LOG" "$THINKER_LOG" \
        "$LOGS_DIR/compare.log" "$NAME" || exit 1
fi
