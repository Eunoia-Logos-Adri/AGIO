#!/usr/bin/env python3
"""One-shot procfs memory snapshot; CC0 1.0, adapted from AGIO Forja 16."""
import argparse
import json
import os
import sys


PROCESS_FIELDS = ("RssAnon", "RssFile", "RssShmem", "VmRSS", "VmHWM", "VmSwap")


def _parse_kib_fields(text, fields, source):
    values = {}
    wanted = set(fields)
    for line in text.splitlines():
        name, separator, raw = line.partition(":")
        if not separator or name not in wanted:
            continue
        parts = raw.split()
        if len(parts) != 2 or parts[1] != "kB":
            raise ValueError(f"{source}: malformed {name} field")
        try:
            value = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"{source}: non-integer {name} field") from exc
        if value < 0:
            raise ValueError(f"{source}: negative {name} field")
        if name in values:
            raise ValueError(f"{source}: duplicate {name} field")
        values[name] = value * 1024

    missing = wanted - values.keys()
    if missing:
        raise ValueError(f"{source}: missing fields: {', '.join(sorted(missing))}")
    return {f"{name}_bytes": values[name] for name in fields}


def snapshot(pid=None, proc_root="/proc"):
    """Return one byte-valued sample; MemAvailable remains a kernel estimate."""
    if pid is None:
        pid = os.getpid()
    if type(pid) is not int or pid <= 0:
        raise ValueError("pid must be a positive integer")

    status_path = os.path.join(proc_root, str(pid), "status")
    meminfo_path = os.path.join(proc_root, "meminfo")
    with open(status_path, encoding="ascii") as status_file:
        process = _parse_kib_fields(
            status_file.read(), PROCESS_FIELDS, status_path
        )
    with open(meminfo_path, encoding="ascii") as meminfo_file:
        host = _parse_kib_fields(
            meminfo_file.read(), ("MemAvailable",), meminfo_path
        )
    return {"pid": pid, "process": process, "host": host}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, default=os.getpid(),
                        help="process to inspect (default: this process)")
    args = parser.parse_args()
    try:
        result = snapshot(args.pid)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
