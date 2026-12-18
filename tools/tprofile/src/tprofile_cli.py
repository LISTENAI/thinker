"""Command line interface for tprofile.

Two modes, selected by the model argument:

- Offline estimation (--input): estimate per-operator cycles for an ONNX
  graph using the ARCS cost model, exporting speedscope/csv/debug.
- On-board measurement (-m/--model): run a packed model.bin on the real chip
  (venus/arcs/venusa) and read the measured tForward time from the chip log.
  When an ONNX input is given as well, the measured time is printed next to
  the offline total estimate.
"""

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import List

from tchipcheck.checker import repository_root
from tchipcheck.measure import measure_time

from .onnx_profile import ONNXProfile


def parse_json_parameter(json_str_or_path: str):
    """Parse JSON parameter from string or file path"""
    if os.path.isfile(json_str_or_path):
        with open(json_str_or_path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        return json.loads(json_str_or_path)


def parse_arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thinker performance profile: offline cycle estimation and on-board measurement"
    )
    parser.add_argument(
        "--input", type=str, help="Path to input ONNX model for offline estimation"
    )
    parser.add_argument(
        "-m", "--model", type=str,
        help="Packed model.bin to run on the chip for on-board measurement",
    )
    parser.add_argument(
        "--output", type=str, help="Path to save the output profile file"
    )
    parser.add_argument(
        "--format", type=str, help="Output format, e.g., csv, speedscope"
    )
    parser.add_argument(
        "--platform", type=str, default="arcs", help="Target platform, e.g., arcs"
    )
    parser.add_argument(
        "--test", action="store_false", help="Run test with a sample model"
    )
    parser.add_argument(
        "--config", type=str, required=False, help="Path to config json str or file"
    )
    parser.add_argument(
        "--asynchro",
        type=bool,
        default=True,
        required=False,
        help="luna/dma, sync or asynchro",
    )
    parser.add_argument("--port", "-b", type=str, help="burn/log serial port")
    parser.add_argument(
        "--log-port", "-l", type=str, help="CP log serial port (venus only)"
    )
    parser.add_argument("--seed", type=int, help="reproducible random input seed")
    parser.add_argument(
        "--timeout", "-t", type=int, default=15,
        help="chip log capture seconds (default: 15)",
    )
    parser.add_argument(
        "--freq", type=float,
        help="chip frequency in MHz to convert estimated cycles to ms",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="print per-operator timings from the chip log (THINKER_PROFILE firmware)",
    )
    parser.add_argument(
        "-o", "--op-csv", nargs="?", const="",
        help="save per-operator timings as CSV (implies --all); optional path, "
             "defaults to profile_<case>.csv in the current directory",
    )
    return parser.parse_args(argv)


def estimate_offline(args: argparse.Namespace) -> int:
    """Run offline cycle estimation and save the formatted result."""
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(message)s",
        filename="log_onnx_profile.txt",
        filemode="w",
    )
    assert os.path.isfile(args.input), f"{args.input} is not a file."
    assert args.format in [
        "speedscope",
        "csv",
        "debug",
    ], f"Format {args.format} is not supported."
    assert args.platform in ["arcs"], f"Platform {args.platform} is not supported."
    assert args.output, "--output is required for offline estimation."

    profiler = ONNXProfile()
    profiler.estimate(args)
    format_result = profiler.get_format_result(format=args.format)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(format_result)
    return 0


def measure_on_board(args: argparse.Namespace):
    """Run on-board measurement; return the result dict or None on failure."""
    profile = args.all or args.op_csv is not None
    try:
        return measure_time(args.model, port=args.port, log_port=args.log_port,
                            seed=args.seed, capture_seconds=args.timeout,
                            profile=profile)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return None


def _profile_lines(result: dict) -> List[str]:
    """Render the per-operator timings as stdout lines."""
    return [f"{p['op_name']} | {p['cycles']} | {p['ms']:.2f} ms | {p['detail']}"
            for p in result["op_profiles"]]


def _dump_profile_csv(result: dict, args: argparse.Namespace):
    """Save the per-operator timings as op_name,cycles,ms,in_shape,out_shape."""
    output = Path(args.op_csv) if args.op_csv else Path.cwd() / f"profile_{result['name']}.csv"
    rows = ["op_name,cycles,ms,in_shape,out_shape"]
    for p in result["op_profiles"]:
        shapes = re.findall(r"\(([^)]*)\)", p["detail"])
        in_shape = re.sub(r"\s+", "", shapes[0]) if len(shapes) > 0 else ""
        out_shape = re.sub(r"\s+", "", shapes[1]) if len(shapes) > 1 else ""
        rows.append(f"{p['op_name']},{p['cycles']},{p['ms']:.2f},{in_shape},{out_shape}")
    output.write_text("\n".join(rows) + "\n")
    print(f"per-operator profile CSV saved to {output}")


def _measure_ok(result: dict) -> bool:
    """True when the timing was found and the final-output CRC matched."""
    return result["inference_ms"] is not None and result.get("crc_success", True)


def _measure_lines(result: dict) -> List[str]:
    if result["inference_ms"] is None:
        return [f"FAIL {result['name']}: no inference time found"]
    lines = [f"PASS {result['name']}: inference time = {result['inference_ms']:.2f} ms"]
    if result["op_profiles"]:
        total_op_ms = sum(p["ms"] for p in result["op_profiles"])
        lines.append(f"PASS {result['name']}: op time total = {total_op_ms:.2f} ms")
    lines.extend(result.get("crc_lines", []))
    return lines


def _heat_color(ratio: float) -> str:
    """Green (0) -> yellow (0.5) -> red (1)."""
    if ratio < 0.5:
        t = ratio * 2.0
        return f"#{int(255 * t):02x}ff00"
    t = (ratio - 0.5) * 2.0
    return f"#ff{int(255 * (1 - t)):02x}00"


def _fit_text(draw, font, text, max_w):
    """Truncate text with an ellipsis so it fits within max_w pixels."""
    if draw.textlength(text, font=font) <= max_w:
        return text
    while text and draw.textlength(text + "...", font=font) > max_w:
        text = text[:-1]
    return text + "..."


def _dump_heatmap_png(result: dict, args: argparse.Namespace, estimate=None):
    """Save a per-operator heatmap bar chart as a PNG file.

    Saves to workspace/profile_<case>_heatmap.png. Bars are colored green ->
    yellow -> red by ms and sized by each operator's share of the total
    per-operator time. The canvas is sized to fit the title and the widest
    operator label (truncated past a limit) and grows with the operator count.
    """
    from PIL import Image, ImageDraw, ImageFont

    profiles = result["op_profiles"]
    if not profiles:
        return
    ms_list = [p["ms"] for p in profiles]
    ms_min, ms_max = min(ms_list), max(ms_list)
    span = (ms_max - ms_min) or 1.0
    total_op_ms = sum(ms_list) or 1.0
    est_cycles = [item[1] for item in estimate] if estimate is not None else None

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        font = ImageFont.truetype(font_path, 18)
        title_font = ImageFont.truetype(font_path, 22)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    inference = (f"{result['inference_ms']:.2f} ms"
                 if result["inference_ms"] is not None else "N/A")
    title = (f"{result['name']} per-operator heatmap ({result['platform']})  |  "
             f"op time total = {total_op_ms:.2f} ms  |  "
             f"inference time (measured) = {inference}  |  "
             f"operators = {len(profiles)}")

    labels = []
    for idx, p in enumerate(profiles):
        pct = p["ms"] / total_op_ms * 100.0
        shapes = re.findall(r"\(([^)]*)\)", p["detail"])
        in_shape = re.sub(r"\s+", "", shapes[0]) if len(shapes) > 0 else ""
        out_shape = re.sub(r"\s+", "", shapes[1]) if len(shapes) > 1 else ""
        est = ""
        if est_cycles is not None and idx < len(est_cycles):
            est = f" est={est_cycles[idx]}"
        labels.append(f"{p['op_name']} | {p['cycles']} | {p['ms']:.2f} ms | "
                      f"{pct:.1f}%{est} | in:{in_shape} out:{out_shape}")

    margin = 20
    bar_area = 500
    header_h = 56
    line_h = 34

    # Measure text once and size the canvas to fit (with a cap on the text
    # column; overlong labels are truncated with an ellipsis).
    probe = ImageDraw.Draw(Image.new("RGB", (16, 16)))
    max_text_w = 900
    label_w = max(probe.textlength(text, font=font) for text in labels)
    text_w = int(min(label_w, max_text_w)) + 10
    labels = [_fit_text(probe, font, text, text_w) for text in labels]
    title_w = probe.textlength(title, font=title_font)
    width = max(margin + text_w + bar_area + margin,
                int(title_w) + margin * 2 + 20)
    height = header_h + line_h * len(profiles) + margin

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((margin, margin - 4), title, fill="black", font=title_font)

    bar_x0 = margin + text_w
    for idx, (p, label) in enumerate(zip(profiles, labels)):
        y = header_h + idx * line_h
        ratio = (p["ms"] - ms_min) / span
        color = _heat_color(ratio)
        pct = p["ms"] / total_op_ms * 100.0
        draw.text((margin, y + 4), label, fill="black", font=font)
        bar_w = int(bar_area * pct / 100.0)
        draw.rectangle([bar_x0, y + 4, bar_x0 + bar_w, y + line_h - 6],
                       fill=color, outline="black")

    output = repository_root() / "workspace" / f"profile_{result['name']}_heatmap.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output)
    print(f"heatmap saved to {output}")


def tprofile(args: argparse.Namespace) -> int:
    """Main entry, dispatch to offline estimation and/or measurement."""
    if args.model and args.input:
        result = measure_on_board(args)
        if result is None:
            return 1
        lines = _measure_lines(result)
        if result["op_profiles"]:
            lines.extend(_profile_lines(result))
        profiler = ONNXProfile()
        estimate = profiler.estimate(args)
        total_cycles = sum(op_cycles for _, op_cycles, _, _, _ in estimate)
        lines.append(f"estimated total cycles = {total_cycles}")
        if args.freq:
            estimated_ms = total_cycles / (args.freq * 1000.0)
            lines.append(f"estimated time = {estimated_ms:.2f} ms @ {args.freq} MHz")
            if result["inference_ms"] is not None:
                lines.append(f"measured time = {result['inference_ms']:.2f} ms")
        if args.output and args.format:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(profiler.get_format_result(format=args.format))
        for line in lines:
            print(line)
        if args.op_csv is not None:
            _dump_profile_csv(result, args)
        if result["op_profiles"]:
            _dump_heatmap_png(result, args, estimate=estimate)
        if args.output and not args.format and args.op_csv is None:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        return 0 if _measure_ok(result) else 1

    if args.model:
        result = measure_on_board(args)
        if result is None:
            return 1
        lines = _measure_lines(result)
        if result["op_profiles"]:
            lines.extend(_profile_lines(result))
        for line in lines:
            print(line)
        if args.op_csv is not None:
            _dump_profile_csv(result, args)
        if result["op_profiles"]:
            _dump_heatmap_png(result, args)
        elif args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        return 0 if _measure_ok(result) else 1

    return estimate_offline(args)


def main(argv=None) -> int:
    args = parse_arguments(argv)
    if not args.model and not args.input:
        print("ERROR: either -m/--model (on-board measurement) or --input "
              "(offline estimation) is required", file=sys.stderr)
        return 1
    if args.freq and not args.input:
        print("ERROR: --freq requires --input for offline estimation",
              file=sys.stderr)
        return 1
    return tprofile(args)


if __name__ == "__main__":
    sys.exit(main())
