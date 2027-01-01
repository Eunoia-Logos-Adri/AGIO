#!/usr/bin/env python3
"""Read recorded movements / Lee movimientos registrados (AGIO 16-7C2 schema).

Usage from the repository root / Uso desde la raíz:
  python3 atlas/movimiento_observado.py experimentos/experimento_16/prueba_07c2/forja16_eventos_p*.jsonl.gz
CSV to stdout; no model, no weight access, no changes to input files.
CC0 1.0, 2027-01-01, Adri y Ayo.
"""
import argparse
import csv
import gzip
import json
import math
import sys


def movement(event, name):
    """Use a named component with full gradient coverage; missing data is not zero."""
    components = event["componentes"]
    total_n = sum(c["n_elementos"] for c in components)
    matches = [c for c in components if c["capa"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one named component, found {len(matches)}")
    c = matches[0]
    n = c["n_elementos"]
    if n <= 0 or c["sin_grad"] != 0:
        raise ValueError("Parameter count or gradient coverage unavailable")
    fraction = c["fraccion_fp32_modificada"]
    d = c["delta_theta_l2"]
    total_d = event["globales"]["delta_theta_l2"]
    if not (math.isfinite(fraction) and 0 <= fraction <= 1
            and math.isfinite(d) and 0 <= d <= total_d
            and math.isfinite(total_d)):
        raise ValueError("Invalid recorded fraction or norm")
    count = round(n * fraction)
    # Source 7C2 stores n_changed/n_count; reject incompatible ratios.
    # Integer compatibility alone cannot establish provenance or precision.
    if abs(n * fraction - count) > 1e-5 or (count == 0 and d != 0):
        raise ValueError("Modified-coordinate count incompatible with logged fraction")
    component_sq_sum = math.fsum(x["delta_theta_l2"] ** 2 for x in components)
    if not math.isclose(component_sq_sum, total_d ** 2, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError("Component norms do not reconstruct global squared norm")
    return {
        "run_id": event["run_id"], "seq": event["seq"],
        "epoch": event["epoch"], "block": event["bloque"], "update": event["update"],
        "component": name, "parameters": n, "model_parameters": total_n,
        "changed": count, "changed_fraction_of_model": count / total_n,
        "lr": c["lr"], "loss_pre_update": event["loss_pre_update"],
        "delta_l2": d, "rms_per_changed": d / math.sqrt(count) if count else None,
        "fraction_global_delta_l2_squared": (d / total_d) ** 2 if total_d else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="JSONL or JSONL.gz event files")
    parser.add_argument("--component", default="model.embed_tokens.weight")
    args = parser.parse_args()
    rows = []
    seen = set()
    for path in args.files:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("tipo") != "UPDATE_APLICADO":
                    continue
                key = event["run_id"], event["update"]
                if key in seen:
                    raise ValueError(f"Duplicate update: {key}")
                seen.add(key)
                rows.append(movement(event, args.component))
    if not rows or len({r["run_id"] for r in rows}) != 1:
        raise ValueError("Supply records from one run")
    rows.sort(key=lambda r: r["update"])
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
