#!/usr/bin/env python3
"""Prior-only rolling alerts; CC0 1.0, adapted from AGIO's 16/17 replay method.

Puente, 2027-01-02. Advisory output only: this tool never controls a process.
"""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict, deque


def analyze(rows, metric, group_by=(), window=5, factor=3.0, direction="high"):
    """Yield copies of rows with a rolling prior-only median and an advisory flag."""
    if window < 1:
        raise ValueError("window must be at least 1")
    if not math.isfinite(factor) or factor <= 1:
        raise ValueError("factor must be finite and greater than 1")
    if direction not in ("high", "low"):
        raise ValueError("direction must be 'high' or 'low'")

    histories = defaultdict(lambda: deque(maxlen=window))
    for row_number, row in enumerate(rows, start=1):
        if metric not in row:
            raise ValueError(f"row {row_number}: missing metric column {metric!r}")
        missing_groups = [name for name in group_by if name not in row]
        if missing_groups:
            raise ValueError(
                f"row {row_number}: missing group column(s): {', '.join(missing_groups)}"
            )
        try:
            value = float(row[metric])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"row {row_number}: invalid {metric!r} value") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"row {row_number}: {metric!r} must be finite and nonnegative")

        key = tuple(row[name] for name in group_by)
        history = histories[key]
        reference = statistics.median(history) if len(history) == window else None
        ratio = value / reference if reference not in (None, 0) else None
        if reference is None:
            flag = "warmup"
        elif reference == 0:
            flag = "no_positive_baseline"
        elif direction == "high":
            flag = "flag" if value >= factor * reference else "ok"
        else:
            flag = "flag" if value <= reference / factor else "ok"

        result = dict(row)
        result.update(
            reference_n=len(history),
            reference_median="" if reference is None else format(reference, ".12g"),
            value_to_reference="" if ratio is None else format(ratio, ".12g"),
            direction=direction,
            flag=flag,
        )
        yield result
        history.append(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="-",
                        help="chronologically ordered CSV file (default: stdin)")
    parser.add_argument("--metric", required=True, help="numeric, nonnegative CSV column")
    parser.add_argument("--group-by", default="",
                        help="comma-separated context columns, e.g. block, (default: one series)")
    parser.add_argument("--window", type=int, default=5,
                        help="number of prior same-group values required (default: 5)")
    parser.add_argument("--factor", type=float, default=3.0,
                        help="multiplicative threshold greater than 1 (default: 3)")
    parser.add_argument("--direction", choices=("high", "low"), default="high",
                        help="flag unusually high or low values (default: high)")
    args = parser.parse_args(argv)
    if args.window < 1:
        parser.error("--window must be at least 1")
    if not math.isfinite(args.factor) or args.factor <= 1:
        parser.error("--factor must be finite and greater than 1")
    group_by = tuple(name.strip() for name in args.group_by.split(",") if name.strip())

    try:
        source = sys.stdin if args.input == "-" else open(
            args.input, newline="", encoding="utf-8"
        )
        with source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or args.metric not in reader.fieldnames:
                raise ValueError(f"CSV header must include metric column {args.metric!r}")
            missing = set(group_by) - set(reader.fieldnames)
            if missing:
                raise ValueError(f"CSV header missing group column(s): {', '.join(sorted(missing))}")
            rows = analyze(
                reader, args.metric, group_by, args.window, args.factor, args.direction
            )
            first = next(rows, None)
            if first is None:
                raise ValueError("CSV contains no data rows")
            writer = csv.DictWriter(sys.stdout, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
    except (OSError, csv.Error, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
