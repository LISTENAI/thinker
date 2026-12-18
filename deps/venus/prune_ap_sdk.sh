#!/usr/bin/env bash
# Pruner for deps/venus/ap_sdk: remove SDK content that the thinker_infer AP
# build (BOARD=csk6_duomotai_devkit, ARCH=arm, SOC=csk6, no shields) never
# uses. Reduces the SDK from ~137MB to ~67MB; the resulting zephyr.bin is
# byte-identical (verified: sha256 match before/after).
#
# Regeneration: ap_sdk is produced from the duomotai_ap .sdk checkout by
# ap_build/prune_sdk.sh; this script is the second stage. To rebuild from
# scratch:
#   cd <venus_chip>/ap_build && ./prune_sdk.sh       # stage 1
#   bash deps/venus/prune_ap_sdk.sh <sdk_dir>        # stage 2 (this script)
#
# Usage:
#   prune_ap_sdk.sh [SDK_DIR]     # default: deps/venus/ap_sdk
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK="${1:-$ROOT/ap_sdk}"

[ -n "${DUOMOTAI_AP:-}" ] || {
    printf '[ERROR] DUOMOTAI_AP is required: the full SDK checkout that stages 1\n' >&2
    printf '        (ap_build/prune_sdk.sh) reads from.\n' >&2
    exit 1
}
SRC_SDK="$DUOMOTAI_AP/.sdk"

[ -d "$SDK/zephyr" ] || { printf '[ERROR] SDK not found: %s\n' "$SDK" >&2; exit 1; }

before=$(du -sm "$SDK" | cut -f1)

# ---------------------------------------------------------------------------
# 1. Architecture / SoC / boards for other targets.
# ---------------------------------------------------------------------------
rm -rf "$SDK"/zephyr/arch/{arc,arm64,mips,nios2,posix,riscv,sparc,x86,xtensa}
rm -rf "$SDK"/zephyr/soc/{arc,arm64,mips,nios2,posix,riscv,sparc,x86,xtensa}
find "$SDK/zephyr/soc/arm" -mindepth 1 -maxdepth 1 \
    ! -name common ! -name Kconfig ! -name CMakeLists.txt -exec rm -rf {} +
find "$SDK/zephyr/boards" -mindepth 1 -maxdepth 1 \
    ! -name shields ! -name common ! -name Kconfig ! -name CMakeLists.txt \
    ! -name deprecated.cmake ! -name index.rst -exec rm -rf {} +

# ---------------------------------------------------------------------------
# 2. CMSIS variants never selected (only HAS_CMSIS_CORE_M is set).
# ---------------------------------------------------------------------------
rm -rf "$SDK/modules/hal/cmsis/CMSIS/{Core_A,Core_R,DSP,NN}"

# ---------------------------------------------------------------------------
# 3. Unused Zephyr driver categories (their Kconfig/CMake source lines are
#    dropped below; the CSK6 peripheral drivers live in csk/drivers).
# ---------------------------------------------------------------------------
DRIVER_DELETE=(adc audio auxdisplay bbram bluetooth can coredump counter crypto
    dac dai display dma edac eeprom espi ethernet fpga fuel_gauge hwinfo i2s i3c
    ieee802154 input ipm kscan led led_strip lora mdio memc mfd mipi_dsi mm
    modem neural_net peci pm_cpu_ops power_domain ps2 ptp_clock pwm regulator
    retained_mem rtc sdhc sensor sip_svc smbus spi syscon video w1 watchdog
    wifi xen)

SUBSYS_DELETE=(bluetooth canbus lorawan mgmt modbus net settings shell testsuite
    usb)

python3 - "$SDK" <<'PYEOF'
import re, pathlib, shutil, sys
z = pathlib.Path(sys.argv[1]) / 'zephyr'
drivers = "adc audio auxdisplay bbram bluetooth can coredump counter crypto dac dai display dma edac eeprom espi ethernet fpga fuel_gauge hwinfo i2s i3c ieee802154 input ipm kscan led led_strip lora mdio memc mfd mipi_dsi mm modem neural_net peci pm_cpu_ops power_domain ps2 ptp_clock pwm regulator retained_mem rtc sdhc sensor sip_svc smbus spi syscon video w1 watchdog wifi xen".split()
subsys = "bluetooth canbus lorawan mgmt modbus net settings shell usb".split()

dk = z / 'drivers/Kconfig'
txt = dk.read_text()
for d in drivers:
    txt = re.sub(rf'^source "drivers/{d}/Kconfig"\s*\n', '', txt, flags=re.M)
dk.write_text(txt)

dc = z / 'drivers/CMakeLists.txt'
txt = dc.read_text()
for d in drivers:
    txt = re.sub(rf'^\s*add_subdirectory_ifdef\([^)]*\b{d}\s*\)\s*\n', '', txt, flags=re.M)
    txt = re.sub(rf'^\s*add_subdirectory\({d}\s*\)\s*\n', '', txt, flags=re.M)
dc.write_text(txt)

sk = z / 'subsys/Kconfig'
txt = sk.read_text()
for s in subsys:
    txt = re.sub(rf'^source "subsys/{s}/Kconfig"\s*\n', '', txt, flags=re.M)
    txt = re.sub(rf'^source "subsys/{s}/[^"]*"\s*\n', '', txt, flags=re.M)
sk.write_text(txt)

sc = z / 'subsys/CMakeLists.txt'
txt = sc.read_text()
for s in subsys:
    txt = re.sub(rf'^\s*add_subdirectory\({s}\s*\)\s*\n', '', txt, flags=re.M)
    txt = re.sub(rf'^\s*add_subdirectory_ifdef\([^)]*\b{s}\s*\)\s*\n', '', txt, flags=re.M)
sc.write_text(txt)

for d in drivers:
    p = z / 'drivers' / d
    if p.exists():
        shutil.rmtree(p)
for s in subsys:
    p = z / 'subsys' / s
    if p.exists():
        shutil.rmtree(p)
print('pruned driver/subsys trees')
PYEOF

# ---------------------------------------------------------------------------
# 4. No shields: remove the shield Kconfig globs (empty globs are hard errors)
#    and guard the shields custom target.
# ---------------------------------------------------------------------------
rm -rf "$SDK/zephyr/boards/shields"/* "$SDK/csk/boards/shields" 2>/dev/null || true
sed -i 's|^source "boards/shields/\*/Kconfig.defconfig"$|# source "boards/shields/*/Kconfig.defconfig"  # pruned: no shields|' \
    "$SDK/zephyr/Kconfig.zephyr"
sed -i 's|^rsource "shields/\*/Kconfig.shield"$|# rsource "shields/*/Kconfig.shield"  # pruned: no shields|' \
    "$SDK/zephyr/boards/Kconfig"
python3 - "$SDK/zephyr/cmake/modules/shields.cmake" <<'PYEOF'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
txt = p.read_text()
old = "add_custom_target(shields ${shields_target_cmd} USES_TERMINAL)"
new = ("if(SHIELD_LIST)\n"
       "  add_custom_target(shields ${shields_target_cmd} USES_TERMINAL)\n"
       "else()\n"
       "  add_custom_target(shields)\n"
       "endif()")
if old in txt:
    p.write_text(txt.replace(old, new))
    print('patched shields.cmake')
else:
    print('shields.cmake already patched')
PYEOF

# ---------------------------------------------------------------------------
# 5. Cross-referenced Kconfig bits that must stay (restored from the source
#    SDK snapshot if they were removed above):
#    - subsys/testsuite (Kconfig.zephyr sources its Kconfig.defconfig)
#    - subsys/net/Kconfig.template.log_config.net (console/Kconfig.gsm_mux)
# ---------------------------------------------------------------------------
if [ ! -f "$SDK/zephyr/subsys/testsuite/Kconfig" ]; then
    rsync -a "$SRC_SDK/zephyr/subsys/testsuite/" "$SDK/zephyr/subsys/testsuite/"
    sed -i 's|^source "subsys/timing/Kconfig"|source "subsys/testsuite/Kconfig"\nsource "subsys/timing/Kconfig"|' \
        "$SDK/zephyr/subsys/Kconfig"
fi
if [ ! -f "$SDK/zephyr/subsys/net/Kconfig.template.log_config.net" ]; then
    mkdir -p "$SDK/zephyr/subsys/net"
    cp "$SRC_SDK/zephyr/subsys/net/Kconfig.template.log_config.net" \
        "$SDK/zephyr/subsys/net/Kconfig.template.log_config.net"
fi

# ---------------------------------------------------------------------------
# 6. Version-control / docs / tests / samples leftovers.
# ---------------------------------------------------------------------------
find "$SDK" -type d \( -name .git -o -name .gitlab -o -name .github \
    -o -name __pycache__ -o -name tests -o -name samples -o -name sample \
    -o -name docs -o -name doc -o -name documentation -o -name examples \
    -o -name tutorials \) -prune -exec rm -rf {} + 2>/dev/null || true

after=$(du -sm "$SDK" | cut -f1)
printf '[prune] %s: %s MB -> %s MB\n' "$SDK" "$before" "$after"
