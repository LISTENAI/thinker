#!/usr/bin/env python3
"""Capture ARCS firmware logs after burning.

ARCS uses a single UART for both burning (3M baud) and runtime logs
(921600 baud). After cskburn finishes it leaves the bridge at the burn
baud, so we re-open the port at 921600, trigger a chip reset with
`cskburn -b 921600 --chip-id` (which also keeps the bridge at 921600),
and record the firmware output until the completion marker or timeout.
"""
import argparse
import subprocess
import sys
import time

import serial

DEFAULT_MARKER = "test_arcs forward success"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="serial device, e.g. /dev/ttyACM0")
    parser.add_argument("output", help="log output file")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--marker", default=DEFAULT_MARKER)
    parser.add_argument("--timeout", type=int, default=20,
                        help="seconds to wait for the marker")
    parser.add_argument("--cskburn", default="cskburn",
                        help="cskburn binary path")
    parser.add_argument("--chip", default="arcs",
                        help="chip family passed to cskburn -C")
    parser.add_argument("--no-reset", action="store_true",
                        help="capture without triggering a chip reset")
    parser.add_argument("--no-clear", action="store_true",
                        help="do not discard pre-reset output (for platforms "
                             "that start outputting immediately after reset)")
    args = parser.parse_args()

    ser = serial.Serial(args.port, baudrate=args.baud, timeout=0.2)
    ser.reset_input_buffer()
    start = time.time()
    buf = []
    triggered = False
    while True:
        chunk = ser.read(4096)
        if chunk:
            buf.append(chunk.replace(b"\x00", b""))
        elapsed = time.time() - start
        data = b"".join(buf)
        if args.marker.encode() in data:
            break
        if elapsed > args.timeout:
            break
        if not args.no_reset and not triggered and elapsed > 1.0:
            triggered = True
            try:
                subprocess.run(
                    [args.cskburn, "-s", args.port, "-b", str(args.baud),
                     "-C", args.chip, "--chip-id"],
                    capture_output=True, timeout=30)
            except (subprocess.SubprocessError, OSError) as exc:
                print(f"warning: chip reset failed: {exc}", file=sys.stderr)
            # The reset command drains the stale pre-reset boot output from
            # the serial line while it runs, and the firmware restarts as
            # soon as the reset lands. By the time cskburn returns, the
            # kernel buffer already holds the fresh post-reset boot, so only
            # drop the local pre-reset buffer. Clearing the kernel buffer
            # here would erase the start of the new boot (PSRAM init and the
            # first CRC lines on fast models).
            if not args.no_clear:
                buf.clear()
            start = time.time()
    data = b"".join(buf)
    with open(args.output, "wb") as fh:
        fh.write(data)
    ser.close()
    ok = args.marker.encode() in data
    print(f"captured {len(data)} bytes in {elapsed:.1f}s, "
          f"marker={'found' if ok else 'NOT FOUND'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
