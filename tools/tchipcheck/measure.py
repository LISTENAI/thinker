"""Measure a packed model's inference time on the chip.

The chip firmware prints one ``tForward cost: X ms`` line per forward pass;
the model's target platform (venus/arcs/venusa) is auto-detected from the
packed model header. With ``profile=True`` the firmware is built with
THINKER_PROFILE so it also prints one line per operator
(``<OpType> | <cycles> | (<in shape>) | (<out shape>) ...``).
"""

import os
import re
from pathlib import Path

from .checker import (case_name, chipcheck_paths, compare_final_crc,
                      detect_platform, repository_root, run_baremetal,
                      run_logged, venus_run_command)

TIME = re.compile(r"tForward cost:\s*(\d+(?:\.\d+)?)\s*ms", re.I)
OP_PROFILE = re.compile(r"^\s*(\S+)\s+\|\s+(\d+)\s+\|\s*(.*)$")

# cycles-per-ms divisors: RISC-V CPU cycle counter -> ms (freq_MHz * 1000).
CYCLES_PER_MS = {"arcs": 300000, "venus": 300000, "venusa": 400000}


def report_time(chip_log, destination=None, label=None):
    """Extract chip inference times from the captured log.

    Returns the maximum measured milliseconds, or None when no time is found.
    When a destination is given, the result line is also written to it.
    """
    chip_lines = chip_log.read_text(errors="replace").splitlines()
    times = [float(match.group(1)) for line in chip_lines for match in TIME.finditer(line)]
    inference_ms = max(times) if times else None
    if inference_ms is not None:
        line = f"PASS {label}: inference time = {inference_ms:.2f} ms\n"
    else:
        line = f"FAIL {label}: no inference time found in {chip_log}\n"
    if destination is not None:
        destination.write_text(line)
    return inference_ms


def parse_op_profiles(chip_log, platform):
    """Parse the THINKER_PROFILE per-operator lines from the captured log.

    Returns a list of dicts with op type name, CPU cycles and ms, or an empty
    list when no profile lines are present.
    """
    divisor = CYCLES_PER_MS.get(platform)
    if divisor is None:
        return []
    profiles = []
    for line in chip_log.read_text(errors="replace").splitlines():
        match = OP_PROFILE.match(line)
        if match is None:
            continue
        cycles = int(match.group(2))
        profiles.append({
            "op_name": match.group(1),
            "cycles": cycles,
            "ms": cycles / divisor,
            "detail": match.group(3).strip(),
        })
    return profiles


def measure_time(model, port=None, log_port=None, seed=None, capture_seconds=15,
                 profile=False):
    """Run one packed model on its target chip, measure tForward time and
    compare the final graph outputs' CRC against the host simulation.

    The firmware prints only the final outputs' crc32_calc lines (no
    intermediate operators); those lines are emitted after the timing output.
    Returns a dict with the case name, platform, measured milliseconds (None
    when the log contains no timing line), the CRC comparison result and the
    captured chip log path.
    """
    if not port:
        raise ValueError("serial port is required (-b/--port)")
    model = Path(model).expanduser().resolve()
    if not model.is_file():
        raise ValueError(f"model not found: {model}")
    platform = detect_platform(model)
    root = repository_root()
    name = case_name(model)
    _, _, logs, chip_log, thinker_log = chipcheck_paths(root, name)
    if platform == "venus":
        env = dict(os.environ, THINKER_ROOT=str(root))
        for directory in (logs, chip_log.parent, thinker_log.parent):
            directory.mkdir(parents=True, exist_ok=True)
        run_cmd = venus_run_command(model, port, log_port, seed, capture_seconds)
        run_cmd += ["--final"]
        if profile:
            run_cmd += ["--profile"]
        run_logged(run_cmd, logs / "venus.log", "Running VENUS chip measurement",
                   env=env, tag="tprofile")
    else:
        result = run_baremetal(model, platform, port, seed, capture_seconds,
                               crc_print="off", profile=profile, tag="tprofile")
        chip_log = result["chip_log"]
        thinker_log = result["thinker_log"]
        run_logged(["bash", str(result["scripts"] / "thinker.sh"), "--final",
                    "-p", platform, "-m", str(result["model"]),
                    "-o", str(thinker_log),
                    *(str(path) for path in result["input_files"])],
                   result["logs"] / "thinker.log", "Running host simulation",
                   env=result["env"], tag="tprofile")
    inference_ms = report_time(chip_log, logs / "compare.log", name)
    crc_success, crc_lines = compare_final_crc(chip_log, thinker_log,
                                               logs / "compare_final.log", name)
    return {"name": name, "platform": platform, "inference_ms": inference_ms,
            "chip_log": chip_log, "crc_success": crc_success,
            "crc_lines": crc_lines,
            "op_profiles": parse_op_profiles(chip_log, platform) if profile else []}
