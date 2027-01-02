"""CC0. Read archived telemetry, never execute either historical Forge.
Usage from repo root: python atlas/estudios/memoria_16_6_7ab/comparar.py
"""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EXPECTED = {
    "06": (1269, "6b5b3ac808e09dfe609bc387544d119f56ac08cd7a673c10728fd203ffef2ce0"),
    "07ab": (481, "2a40af1936c473da0022baf4e741fff25df1039b85657b08bbfa3f2865368b3e"),
}

def read(trial):
    files = sorted((ROOT / "experimentos" / "experimento_16" / ("prueba_" + trial)).glob("forja16_eventos*.jsonl.gz"))
    digest = hashlib.sha256()
    rows = []
    for path in files:
        with gzip.open(path, "rb") as stream:
            for line in stream:
                digest.update(line)
                rows.append(json.loads(line))
    if (len(rows), digest.hexdigest()) != EXPECTED[trial]:
        raise ValueError(f"{trial}: input count or digest differs")
    if len({r["run_id"] for r in rows}) != 1 or len({r["seq"] for r in rows}) != len(rows):
        raise ValueError("ambiguous record identities")
    return rows

def select(rows, kind, key):
    out = {}
    for r in rows:
        if r["tipo"] == kind:
            k = r[key]
            if k in out:
                raise ValueError(f"duplicate {kind} {k}")
            out[k] = r
    return out

def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    a, b = [read(t) for t in EXPECTED]
    for event, keys in [("RUN_START", ("hash_maestro_base", "max_len", "n_bloques", "num_parametros")),
                        ("INTEGRIDAD_CIMIENTO", ("sha256", "tamanos"))]:
        p, q = [next(r for r in d if r["tipo"] == event) for d in (a, b)]
        if any(p[k] != q[k] for k in keys):
            raise ValueError("different recorded starting geometry")
    updates = [select(d, "UPDATE_APLICADO", "update") for d in (a, b)]
    atmas = [select(d, "ATMA_UPDATE", "update") for d in (a, b)]
    records = []
    for u in range(1, 21):
        p, q = [d[u] for d in updates]
        x, y = [d[u] for d in atmas]
        if len({(r["epoch"], r["bloque"], r["update"]) for r in (p, q, x, y)}) != 1:
            raise ValueError("different block or update identities")
        if p["lr_efectivos"].keys() != q["lr_efectivos"].keys() or len(p["lr_efectivos"]) != 291:
            raise ValueError("different LR geometry")
        d = {"update": u, "epoch": p["epoch"], "block": p["bloque"],
             "different_lr_count": sum(p["lr_efectivos"][k] != q["lr_efectivos"][k] for k in p["lr_efectivos"])}
        for t, r, m in [("06", p, x), ("07ab", q, y)]:
            d.update({f"{k}_{t}": v for k, v in {
                "seq_update": r["seq"], "seq_atma": m["seq"],
                "loss": r["loss_pre_update"],
                "accuracy": r["prediccion_pre_update"]["top1_accuracy"],
                "grad_l2": r["globales"]["grad_l2"],
                "actual_delta_l2": r["globales"]["delta_theta_l2"],
                "theoretical_delta_l2": r["globales"]["delta_theta_teorico_l2"],
                "step_s": r["tiempos"]["step_s"],
                "forward_s": r["tiempos"]["forward_s"],
                "atma_s": m["segundos"],
                "calculation_s": m["segundos_calculo_sin_optimizador"],
                "direct_regions": len(m["directas"]),
                "min_memavailable_gib": m["min_memavailable_calculo_gib"],
                "rss_anon_gib": m["memoria_proceso"]["RssAnon_gib"],
                "rss_file_gib": m["memoria_proceso"]["RssFile_gib"],
                "rss_gib": m["memoria_proceso"]["VmRSS_gib"],
                "hwm_gib": m["memoria_proceso"]["VmHWM_gib"],
                "swap_gib": m["memoria_proceso"]["VmSwap_gib"],
            }.items()})
        if any(not math.isfinite(v) for v in d.values()):
            raise ValueError("nonfinite telemetry")
        records.append(d)
    panel = [select(d, "TESTIGOS_LOSS", "epoch") for d in (a, b)]
    witnesses = []
    names = [f"B{i}_dentro_cimiento" for i in range(1, 5)] + ["EXTERNO_NO_ENTRENABLE"]
    for e in range(1, 6):
        p, q = [d[e] for d in panel]
        for k in names:
            x, y = [r["resultados"][k] for r in (p, q)]
            if x["tokens"] != y["tokens"]:
                raise ValueError("different witness size")
            witnesses.append({"epoch": e, "witness": k, "tokens": x["tokens"],
                              "seq_06": p["seq"], "seq_07ab": q["seq"],
                              "loss_06": x["loss"], "loss_07ab": y["loss"]})
    write("updates.csv", records)
    write("testigos.csv", witnesses)
    for t in EXPECTED:
        for k, fn in [("step_s", sum), ("atma_s", sum), ("calculation_s", sum),
                      ("rss_anon_gib", median), ("rss_file_gib", median), ("rss_gib", median),
                      ("hwm_gib", max), ("min_memavailable_gib", min), ("swap_gib", max)]:
            print(t, k, fn(r[f"{k}_{t}"] for r in records))
        print(t, "E5 internal mean", mean(r[f"loss_{t}"] for r in witnesses
                                             if r["epoch"] == 5 and r["witness"].startswith("B")))
    print("Maximum paired loss gap", max(abs(r["loss_06"] - r["loss_07ab"]) for r in records))

if __name__ == "__main__":
    main()
