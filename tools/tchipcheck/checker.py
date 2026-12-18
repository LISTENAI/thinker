"""Run a packed model on the chip and host simulator and compare their CRCs."""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys


PLATFORMS = ("venus", "arcs", "venusa")
RESERVED_PLATFORM = {0: "venus", 2: "arcs", 3: "venusa"}
RESERVED_OFFSET = 60
CRC = re.compile(r"crc32_calc\s*=\s*(0x[0-9a-fA-F]{8})(?=[,\s]|$)", re.I)
RECORD = re.compile(r"crc32_calc\s*=\s*0x[0-9a-fA-F]{8}.*name\s*=\s*(\S*)", re.I)

try:
    from . import moss
except ImportError:
    moss = None


def repository_root():
    """Find the checkout containing the chip firmware and helper scripts."""
    override = os.environ.get("THINKER_ROOT")
    candidates = [Path(override)] if override else [Path.cwd(), Path(__file__).resolve()]
    for candidate in candidates:
        for root in (candidate, *candidate.parents):
            if (root / "tools/tchipcheck/scripts/build_firmware.sh").is_file() and (root / "executor").is_dir():
                return root.resolve()
    raise ValueError("Thinker checkout not found; run from the repository or set THINKER_ROOT")


def detect_platform(model):
    """Read the platform tag embedded in a packed model.bin and return its name."""
    with open(model, "rb") as fh:
        header = fh.read(RESERVED_OFFSET + 4)
    if len(header) < RESERVED_OFFSET + 4:
        raise ValueError(f"file too small for tModelHeader: {len(header)} bytes")
    (reserved,) = struct.unpack_from("<i", header, RESERVED_OFFSET)
    if reserved not in RESERVED_PLATFORM:
        raise ValueError(f"unsupported platform tag {reserved} in model header (expected 0=venus, 2=arcs, 3=venusa)")
    return RESERVED_PLATFORM[reserved]


def platform_layout(root, platform):
    path = root / "deps" / platform / "chipcheck.json"
    try:
        config = json.loads(path.read_text())
        layout = {key: int(config[key], 0) for key in
                  ("flash_base", "flash_size", "model_address", "input_alignment")}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{platform} chipcheck layout is not configured in {path}: {exc}") from exc
    base, size, model, alignment = (layout[key] for key in
                                    ("flash_base", "flash_size", "model_address", "input_alignment"))
    if size <= 0 or alignment <= 0 or model <= base or model >= base + size:
        raise ValueError(f"invalid chipcheck flash layout in {path}")
    return layout


def run_logged(command, log, description, env=None, tag="tchipchecker"):
    print(f"[{tag}] {description}", flush=True)
    with log.open("w") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT,
                                check=False, env=env)
    if result.returncode:
        raise RuntimeError(f"{description} failed (exit={result.returncode}); see {log}")


def pack_image(segments, destination, flash_base, flash_size, tag="tchipchecker"):
    """Write firmware, resource and inputs at their flash addresses."""
    offsets = [(address - flash_base, Path(path)) for address, path in segments]
    for offset, path in offsets:
        if offset < 0 or offset + path.stat().st_size > flash_size:
            raise ValueError(f"flash image exceeds capacity: {path}")
    ordered = sorted((offset, offset + path.stat().st_size) for offset, path in offsets)
    if any(end > next_start for (_, end), (next_start, _) in zip(ordered, ordered[1:])):
        raise ValueError("firmware, model and input flash ranges overlap")
    end = max(stop for _, stop in ordered)
    with destination.open("wb") as target:
        # Fill gaps with erased-flash bytes; avoid allocating the whole image.
        block = b"\xff" * 65536
        for _ in range(end // len(block)):
            target.write(block)
        target.write(block[:end % len(block)])
        for offset, path in offsets:
            target.seek(offset)
            with path.open("rb") as source:
                while chunk := source.read(65536):
                    target.write(chunk)
    print(f"[{tag}] flash image: {destination} ({end} bytes)", flush=True)


def compare_crc(chip_log, thinker_log, destination, label):
    chip_lines = chip_log.read_text(errors="replace").splitlines()
    thinker_lines = thinker_log.read_text(errors="replace").splitlines()
    chip = [match.group(1).lower() for line in chip_lines for match in CRC.finditer(line)]
    thinker = [match.group(1).lower() for line in thinker_lines for match in CRC.finditer(line)]
    names = [match.group(1) or "<unknown>" for line in thinker_lines if (match := RECORD.search(line))]
    lines = []
    for index, (left, right) in enumerate(zip(chip, thinker)):
        name = names[index] if index < len(names) else "<unknown>"
        lines.append(f"  index={index} name={name} chip={left} thinker={right} result={'PASS' if left == right else 'FAIL'}")
    success = bool(chip and thinker) and chip == thinker
    lines.append(f"{'PASS' if success else 'FAIL'} {label}: chip={len(chip)}, thinker={len(thinker)} CRC values")
    destination.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return success


def compare_final_crc(chip_log, thinker_log, destination, label):
    """Compare the final graph outputs' CRCs between chip and host logs.

    Both logs contain only the final outputs' crc32_calc lines (in the same
    order), so the comparison is positional. Returns (success, lines) and
    writes the result lines to ``destination`` without printing them, so the
    caller can order the timing output before the CRC output.
    """
    chip_lines = chip_log.read_text(errors="replace").splitlines()
    thinker_lines = thinker_log.read_text(errors="replace").splitlines()
    chip = [match.group(1).lower() for line in chip_lines for match in CRC.finditer(line)]
    thinker = [match.group(1).lower() for line in thinker_lines for match in CRC.finditer(line)]
    names = [match.group(1) or "<unknown>" for line in thinker_lines if (match := RECORD.search(line))]
    lines = []
    for index, (left, right) in enumerate(zip(chip, thinker)):
        name = names[index] if index < len(names) else "<unknown>"
        lines.append(f"  output={index} name={name} chip={left} thinker={right} result={'PASS' if left == right else 'FAIL'}")
    success = bool(chip and thinker) and chip == thinker
    lines.append(f"{'PASS' if success else 'FAIL'} {label}: chip={len(chip)}, thinker={len(thinker)} final output CRC values")
    destination.write_text("\n".join(lines) + "\n")
    return success, lines


def case_name(model):
    """Case directory name: the model file stem, or the parent directory
    name for generic 'model.bin' files so each case keeps its own logs."""
    return model.parent.name if model.stem == "model" else model.stem


def chipcheck_paths(root, name):
    """Output directories and log paths for one packed-model case."""
    out = root / "output_chipcheck"
    case = out / name
    logs = case / "logs"
    chip_log = case / "chip_output_log" / f"{name}.txt"
    thinker_log = case / "simulation_output_log" / f"{name}.txt"
    return out, case, logs, chip_log, thinker_log


def run_baremetal(model, platform, port=None, seed=None, capture_seconds=15,
                  crc_print="on", profile=False, tag="tchipchecker"):
    """Prepare inputs, build firmware, burn the flash image and capture the
    chip log for one packed model.

    crc_print ("on"/"off") controls THINKER_RESULT_CRC_PRINT in the firmware
    build; use "off" for time-only runs. profile enables THINKER_PROFILE so
    the firmware prints per-operator timings. Returns a dict with the case
    paths, logs and input files.
    """
    if platform not in PLATFORMS:
        raise ValueError(f"unsupported platform: {platform}")
    if not port:
        raise ValueError("serial port is required (-b/--port)")
    if capture_seconds < 1:
        raise ValueError("capture_seconds must be positive")
    if crc_print not in ("on", "off"):
        raise ValueError(f"crc_print must be on or off, got {crc_print}")
    model = Path(model).expanduser().resolve()
    if not model.is_file():
        raise ValueError(f"model not found: {model}")
    root = repository_root()
    layout = platform_layout(root, platform)
    env = dict(os.environ, THINKER_ROOT=str(root))
    scripts = root / "tools/tchipcheck/scripts"
    name = case_name(model)
    out, case, logs, chip_log, thinker_log = chipcheck_paths(root, name)
    inputs = case / "inputs"
    for directory in (inputs, logs, chip_log.parent, thinker_log.parent):
        directory.mkdir(parents=True, exist_ok=True)

    parse_log = logs / "parse.log"
    run_logged([sys.executable, str(scripts / "parse_model_bin.py"), str(model)], parse_log, "Parsing model", tag=tag)
    generate = [sys.executable, str(scripts / "generate_inputs_from_bin.py"), str(model), "--outdir", str(inputs)]
    if seed is not None:
        generate += ["--seed", str(seed)]
    print(f"[{tag}] Generating inputs", flush=True)
    result = subprocess.run(generate, capture_output=True, text=True, check=False)
    (logs / "generate.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"input generation failed; see {logs / 'generate.log'}")
    names = [line.split("\t", 1)[0] for line in result.stdout.splitlines() if "\t" in line]
    if not names:
        raise RuntimeError(f"input generation produced no inputs; see {logs / 'generate.log'}")
    input_files = [inputs / (re.sub(r"[^A-Za-z0-9_.-]", "_", item) + ".bin") for item in names]
    combined = inputs / "input_all.bin"
    model_addr = layout["model_address"]
    alignment = layout["input_alignment"]
    input_addr = (model_addr + model.stat().st_size + alignment - 1) // alignment * alignment
    firmware = out / "build" / platform / "test_thinker.bin"
    firmware.unlink(missing_ok=True)
    build_cmd = ["bash", str(scripts / "build_firmware.sh"), "-p", platform,
                 "--crc", crc_print, "--profile", "on" if profile else "off",
                 hex(model_addr), str(model.stat().st_size), "--input", hex(input_addr),
                 str(combined.stat().st_size)]
    run_logged(build_cmd, logs / "build.log", "Building firmware", tag=tag)
    if not firmware.is_file():
        raise RuntimeError(f"firmware not found: {firmware}")
    image = case / "flash_image.bin"
    pack_image([(layout["flash_base"], firmware), (model_addr, model),
                (input_addr, combined)], image, layout["flash_base"], layout["flash_size"],
               tag=tag)
    run_logged(["bash", str(scripts / "burn.sh"), "-p", platform, "-b", port,
                "-t", str(capture_seconds), "-i", str(image), "-o", str(chip_log)],
               logs / "burn.log", "Burning image and capturing chip log", env=env, tag=tag)
    return {"root": root, "env": env, "scripts": scripts, "name": name,
            "case": case, "logs": logs, "chip_log": chip_log,
            "thinker_log": thinker_log, "input_files": input_files,
            "model": model}


def check(model, platform="arcs", port=None, seed=None, capture_seconds=15):
    """Validate one packed model; return True if all CRC values match."""
    result = run_baremetal(model, platform, port, seed, capture_seconds,
                           crc_print="on")
    run_logged(["bash", str(result["scripts"] / "thinker.sh"), "-p", platform,
                "-m", str(result["model"]), "-o", str(result["thinker_log"]),
                *(str(path) for path in result["input_files"])],
               result["logs"] / "thinker.log", "Running host simulation",
               env=result["env"])
    return compare_crc(result["chip_log"], result["thinker_log"],
                       result["logs"] / "compare.log", result["name"])


def venus_run_command(model, port, log_port=None, seed=None, capture_seconds=15):
    """Build the scripts/venus/run.sh invocation for one packed model."""
    venus = repository_root() / "tools/tchipcheck/scripts" / "venus"
    run_cmd = ["bash", str(venus / "run.sh"), "-m", str(model), "-b", port]
    if log_port:
        run_cmd += ["-l", log_port]
    run_cmd += ["-t", str(capture_seconds)]
    if seed is not None:
        run_cmd += ["--seed", str(seed)]
    return run_cmd


def check_venus(model, port=None, log_port=None, seed=None, capture_seconds=15):
    """Run a VENUS (AP+CP) model and compare chip vs host CRCs."""
    if not port:
        raise ValueError("burn serial port is required (-b/--port)")
    model = Path(model).expanduser().resolve()
    if not model.is_file():
        raise ValueError(f"model not found: {model}")
    root = repository_root()
    env = dict(os.environ, THINKER_ROOT=str(root))
    name = case_name(model)
    out, case, logs, chip_log, thinker_log = chipcheck_paths(root, name)
    for directory in (logs, chip_log.parent, thinker_log.parent):
        directory.mkdir(parents=True, exist_ok=True)

    run_logged(venus_run_command(model, port, log_port, seed, capture_seconds),
               logs / "venus.log", "Running VENUS chipcheck pipeline", env=env)
    return compare_crc(chip_log, thinker_log, logs / "compare.log", name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare chip and host CRCs for a packed Thinker model")
    parser.add_argument("--model", "-m", required=True, help="packed model.bin path")
    parser.add_argument("--port", "-b", required=True, help="burn/log serial port")
    parser.add_argument("--log-port", "-l", help="CP log serial port (venus only)")
    parser.add_argument("--seed", type=int, help="reproducible random input seed")
    parser.add_argument("--timeout", "-t", type=int, default=15, help="chip log capture seconds (default: 15)")
    if moss is not None:
        moss.add_arguments(parser)
    if moss is None and "--moss" in (argv if argv is not None else sys.argv[1:]):
        print("[tchipchecker] ERROR: MOSS support is not available in this checkout",
              file=sys.stderr)
        return 1
    args = parser.parse_args(argv)
    if moss is not None:
        moss.validate(parser, args)
    try:
        if moss is not None and args.moss:
            return moss.run(args)
        platform = detect_platform(args.model)
        if platform == "venus":
            return 0 if check_venus(args.model, args.port, args.log_port, args.seed,
                                    args.timeout) else 1
        return 0 if check(args.model, platform, args.port, args.seed, args.timeout) else 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[tchipchecker] ERROR: {exc}", file=sys.stderr)
        return 1
