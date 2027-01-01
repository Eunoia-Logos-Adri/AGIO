#!/usr/bin/env python3
"""Replay AGIO 16/17 alerts using only earlier homologous updates.
Reproduce from repository root with experiment event gzip parts in order.
Default emits update CSV; --panel is a separate pass for outcomes.
CC0, 2027-01-01. No model or training, inputs stay untouched.
"""
import argparse
import csv
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict, deque

METRICS = ("loss", "grad", "delta")
NAMES = {"model.embed_tokens.weight", "lm_head.weight"}

def events(paths):
    run, prev = None, None
    for p in paths:
        opener = gzip.open if p.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                if run is None:
                    run = e["run_id"]
                seq = e["seq"]
                if e["run_id"] != run or (prev is not None and seq != prev + 1):
                    raise ValueError("Mixed run, missing or unordered sequence")
                prev = seq
                yield e

def nonnegative(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError("Missing or invalid measure")
    return x

def alerts(paths):
    history = defaultdict(lambda: deque(maxlen=5))
    prev = 0
    for e in events(paths):
        if e["tipo"] != "UPDATE_APLICADO":
            continue
        if e["update"] != prev + 1:
            raise ValueError("Missing or unordered update")
        prev = e["update"]
        b = e["bloque"]
        g = e["globales"]
        values = {k: nonnegative(x) for k,x in zip(METRICS,
                  (e["loss_pre_update"], g["grad_l2"], g["delta_theta_l2"]))}
        components = e["componentes"]
        ds = [nonnegative(c["delta_theta_l2"])**2 for c in components]
        if not math.isclose(math.fsum(ds), values["delta"]**2, rel_tol=1e-9):
            raise ValueError("Inconsistent component norms")
        if sorted(c["capa"] for c in components if c["capa"] in NAMES) != sorted(NAMES):
            raise ValueError("Missing or repeated embedding/head")
        share = (math.fsum(d for c,d in zip(components,ds) if c["capa"] in NAMES)
                 / math.fsum(ds)) if values["delta"] else None
        row = dict(run=e["run_id"],seq=e["seq"],epoch=e["epoch"],block=b,update=prev,
                   timestamp=e["timestamp_utc"],share=share,
                   share90=None if share is None else int(share>=.9))
        h = history[b]
        for k,v in values.items():
            baseline = statistics.median(x[k] for x in h) if len(h)==5 else None
            ratio = v/baseline if baseline is not None and baseline>0 else None
            row.update({k:v, k+"_med5":baseline, k+"_ratio":ratio,
                        k+"_flag3":None if ratio is None else int(ratio>=3),
                        k+"_flag2":None if ratio is None else int(ratio>=2)})
        yield row
        h.append(values)

def panels(paths):
    ids, prev, last_epoch = None,None,0
    for e in events(paths):
        if e["tipo"] != "TESTIGOS_LOSS":
            continue
        pairs = {k:nonnegative(v["loss"]) for k,v in e["resultados"].items()
                 if k.startswith("B") and "_dentro_cimiento" in k}
        if len(pairs)!=4 or any(v<=0 for v in pairs.values()):
            raise ValueError("Incomplete fixed panel")
        if ids is None: ids=set(pairs)
        if set(pairs)!=ids or e["epoch"]!=last_epoch+1:
            raise ValueError("Changed panel identity or missing epoch")
        mean=statistics.mean(pairs.values())
        ratio=mean/prev if prev is not None else None
        yield dict(run=e["run_id"],seq=e["seq"],epoch=e["epoch"],timestamp=e["timestamp_utc"],
                   mean=mean,ratio=ratio,episode=None if ratio is None else int(ratio>=2))
        prev,last_epoch=mean,e["epoch"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",action="store_true")
    p.add_argument("files",nargs="+")
    a=p.parse_args()
    rows=panels(a.files) if a.panel else alerts(a.files)
    first=next(rows,None)
    if first is None: raise ValueError("No matching events")
    writer=csv.DictWriter(sys.stdout,fieldnames=first.keys())
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)

if __name__=="__main__":
    main()
