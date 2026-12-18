#!/usr/bin/env bash
# Shared helpers for the VENUS (CSK6) chipcheck scripts.

VENUS_SCRIPTS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_thinker_root() {
    local candidate="${THINKER_ROOT:-}"
    if [ -z "$candidate" ]; then
        candidate="$(cd "$VENUS_SCRIPTS_ROOT/../../.." && pwd)"
    fi
    while [ "$candidate" != "/" ]; do
        if [ -d "$candidate/executor" ] &&
           [ -f "$candidate/tools/tchipcheck/scripts/build_firmware.sh" ]; then
            printf '%s' "$candidate"
            return 0
        fi
        candidate="$(dirname "$candidate")"
    done
    return 1
}

if ! THINKER_ROOT="$(find_thinker_root)"; then
    printf 'error: thinker checkout not found (set THINKER_ROOT)\n' >&2
    exit 1
fi

DEPS_ROOT="$THINKER_ROOT/deps/venus"
EXECUTOR_ROOT="$THINKER_ROOT/executor"
CHIPCHECK_SCRIPTS="$THINKER_ROOT/tools/tchipcheck/scripts"

# Platform configuration (paths, boards, flash offsets) + programmer settings.
source "$DEPS_ROOT/chipcheck_build.env"
source "$DEPS_ROOT/chipcheck.env"

# Xtensa toolchain (libthinker.a + CP firmware).
XT_DEVTOOLS=${XT_DEVTOOLS:-/opt/hifi4}
XTENSA_RI=${XTENSA_RI:-RI-2021.7}
XTENSA_CORE=${XTENSA_CORE:-venus_hifi4}
export XT_DEVTOOLS
export XTENSAD_LICENSE_FILE=${XTENSAD_LICENSE_FILE:-36602@172.30.96.53}

# Python: host-side scripts need numpy; the CP build only needs a vanilla
# python3 (its kconfig frontend vendors kconfiglib).
HOST_PYTHON=${HOST_PYTHON:-python3}
CP_PYTHON=${CP_PYTHON:-python3}

# All build artifacts live under output_chipcheck (gitignored).
OUT_ROOT="${AUTO_TEST_TIME_OUTPUT_DIR:-$THINKER_ROOT/output_chipcheck}"
VENUS_BUILD_ROOT="$OUT_ROOT/build/venus"

# Burn settings.
CSKBURN_BIN=${CSKBURN_BIN:-$CHIPCHECK_BURN_TOOL}
CSKBURN_CHIP=${CSKBURN_CHIP:-$CHIPCHECK_CHIP}
CSKBURN_BAUD=${CSKBURN_BAUD:-$CHIPCHECK_BURN_BAUD}
LOG_BAUD=${LOG_BAUD:-$CHIPCHECK_LOG_BAUD}
BURN_PORT=${BURN_PORT:-${CHIPCHECK_DEFAULT_PORT:-/dev/ttyUSB0}}
LOG_PORT=${LOG_PORT:-${CHIPCHECK_DEFAULT_LOG_PORT:-/dev/ttyUSB1}}
COMPLETION_MARKER=${VENUS_COMPLETION_MARKER:-"Forward end"}

log()  { printf '[venus_chipcheck] %s\n' "$*"; }
fail() { printf '[venus_chipcheck] ERROR: %s\n' "$*" >&2; exit 1; }

require_file() { [ -f "$1" ] || fail "file not found: $1"; }
require_dir()  { [ -d "$1" ] || fail "directory not found: $1"; }
require_exec() { command -v "$1" >/dev/null 2>&1 || fail "command not found: $1"; }
