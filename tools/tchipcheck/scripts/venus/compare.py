#!/usr/bin/env python3
"""Compare crc32_calc values between the chip log and the host simulation log."""

import re
import sys

CRC = re.compile(r"crc32_calc\s*=\s*(0x[0-9a-fA-F]{8})(?=[,\s]|$)", re.I)
RECORD = re.compile(r"crc32_calc\s*=\s*0x[0-9a-fA-F]{8}.*name\s*=\s*(\S*)", re.I)


def main():
    if len(sys.argv) != 5:
        print("usage: compare.py chip_log thinker_log output name", file=sys.stderr)
        return 2
    chip_log, thinker_log, output, name = sys.argv[1:]

    chip_lines = open(chip_log, errors="replace").read().splitlines()
    thinker_lines = open(thinker_log, errors="replace").read().splitlines()

    chip = [m.group(1).lower() for line in chip_lines for m in CRC.finditer(line)]
    thinker = [m.group(1).lower() for line in thinker_lines for m in CRC.finditer(line)]
    names = [m.group(1) or "<unknown>" for line in thinker_lines for m in RECORD.finditer(line)]

    lines = []
    for index, (left, right) in enumerate(zip(chip, thinker)):
        nm = names[index] if index < len(names) else "<unknown>"
        lines.append(f"  index={index} name={nm} chip={left} thinker={right} "
                     f"result={'PASS' if left == right else 'FAIL'}")

    success = bool(chip and thinker) and chip == thinker
    lines.append(f"{'PASS' if success else 'FAIL'} {name}: chip={len(chip)}, thinker={len(thinker)} CRC values")

    with open(output, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
