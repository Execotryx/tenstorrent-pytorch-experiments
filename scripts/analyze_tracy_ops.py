"""Merge the small, essential Tracy/TT-Metal CSV set into one text report."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_PATTERNS = (
    ".tracy_artifacts/.logs/cpp_device_perf_report.csv",
    ".tracy_artifacts/.logs/profile_log_device.csv",
    ".tracy_artifacts/reports/*/ops_perf_results_*.csv",
    ".tracy_artifacts/reports/*/profile_log_device.csv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("tracy_analysis.log"))
    parser.add_argument("--top", type=int, default=25)
    return parser.parse_args()


def find_inputs(root: Path) -> list[Path]:
    found: set[Path] = set()
    for pattern in DEFAULT_PATTERNS:
        found.update(path for path in root.glob(pattern) if path.is_file())
    return sorted(found)


def summarize(path: Path, top: int) -> str:
    frame = pd.read_csv(path)
    lines = [f"FILE: {path}", f"SHAPE: {frame.shape}", "COLUMNS:"]
    lines.extend(f"  - {column}" for column in frame.columns)

    numeric = frame.select_dtypes(include="number")
    if not numeric.empty:
        lines.append("NUMERIC SUMMARY:")
        lines.append(numeric.describe().transpose().to_string())

    duration_candidates = [
        column
        for column in frame.columns
        if any(token in column.lower() for token in ("duration", "latency", "time", "cycle"))
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    for column in duration_candidates[:3]:
        lines.append(f"TOP {top} BY {column}:")
        lines.append(frame.nlargest(top, column).to_string(index=False))
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    inputs = find_inputs(args.root)
    if not inputs:
        raise SystemExit("No essential Tracy CSV files found")
    report = "\n\n".join(summarize(path, args.top) for path in inputs) + "\n"
    args.output.write_text(report, encoding="utf-8")
    print(f"wrote {args.output} from {len(inputs)} input files")


if __name__ == "__main__":
    main()
