"""Held-out simulation for adaptive branch repair.

The baseline always performs a complete multi-source replan after a closure.
The adaptive policy first computes the cheap detached-branch transfer candidate.
It uses a threshold learned on whole layouts held out from the test layouts. A
transfer is accepted when its predicted makespan ratio is below that threshold,
otherwise the policy falls back to the complete replan. The route validity and
the work values are read from the independently audited protocol tables.
"""
from __future__ import annotations
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "protocol" / "report"
OUT = Path(__file__).resolve().parent / "results"


def read(name):
    with (REPORT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["layout"], int(r["u"]), int(r["v"])


def quantile(values, p):
    values = sorted(values)
    return values[max(0, math.ceil(p * len(values)) - 1)]


def load():
    obstruction = {key(r): r for r in read("obstruction_cases.csv")}
    recovery = {key(r): r for r in read("recovery.csv")}
    transfer = {key(r): r for r in read("transfer.csv")}
    assert len(obstruction) == 7882 and len(recovery) == 709 and len(transfer) == 709
    layouts = sorted({r["layout"] for r in obstruction.values()})
    assert len(layouts) == 20
    return obstruction, recovery, transfer, layouts


def ratio_from(policy, c, b, t):
    status = c["status"]
    original = float(c["old_makespan"])
    if status == "local":
        return float(c["fixed_order_makespan"]) / original, "local"
    if status == "unreachable":
        return None, "unreachable"
    row = t[key(c)]
    if policy == "bfs":
        return float(row["new_bfs"]) / original, "bfs"
    if policy == "transfer":
        return float(row["transfer"]) / original, "transfer"
    raise ValueError(policy)


def adaptive(c, transfer, threshold):
    if c["status"] != "reassign_bound":
        return ratio_from("bfs", c, {}, transfer)
    r = transfer[key(c)]
    if float(r["transfer"]) / float(r["original"]) <= threshold:
        return float(r["transfer"]) / float(r["original"]), "transfer"
    return float(r["new_bfs"]) / float(r["original"]), "bfs"


def score(cases, transfer, threshold):
    chosen = []
    for c in cases:
        ratio, method = adaptive(c, transfer, threshold)
        if ratio is not None:
            chosen.append((ratio, method))
    return mean(x[0] for x in chosen), chosen


def metrics(cases, transfer, threshold=None):
    baseline, oracle, selected = [], [], []
    method = defaultdict(int)
    for c in cases:
        rb, mb = ratio_from("bfs", c, {}, transfer)
        if c["status"] == "reassign_bound":
            rt, _ = ratio_from("transfer", c, {}, transfer)
            ro = min(rb, rt)
        else:
            ro = rb
        if rb is not None:
            baseline.append(rb)
            oracle.append(ro)
        if threshold is not None:
            ra, ma = adaptive(c, transfer, threshold)
            method[ma] += 1
            if ra is not None:
                selected.append(ra)
    result = {
        "tasks": len(cases),
        "solvable": len(baseline),
        "unreachable": sum(c["status"] == "unreachable" for c in cases),
        "coverage_if_no_new_entry": len(baseline) / len(cases),
        "baseline_mean_ratio": mean(baseline),
        "baseline_median_ratio": median(baseline),
        "baseline_p95_ratio": quantile(baseline, .95),
        "baseline_p99_ratio": quantile(baseline, .99),
        "oracle_mean_ratio": mean(oracle),
        "oracle_median_ratio": median(oracle),
    }
    if threshold is not None:
        result.update({
            "threshold": threshold,
            "adaptive_mean_ratio": mean(selected),
            "adaptive_median_ratio": median(selected),
            "adaptive_p95_ratio": quantile(selected, .95),
            "adaptive_p99_ratio": quantile(selected, .99),
            "mean_improvement_vs_baseline": 1 - mean(selected) / mean(baseline),
            "tasks_no_slower_than_baseline": sum(a <= b + 1e-12 for a, b in zip(selected, baseline)),
            "method_counts": dict(method),
            "estimated_full_replans": method["bfs"],
            "transfer_decisions": method["transfer"],
        })
    return result


def main():
    obstruction, recovery, transfer, layouts = load()
    train = set(layouts[:14])
    test = set(layouts[14:])
    assert train.isdisjoint(test) and len(train) == 14 and len(test) == 6
    candidates = [round(1 + i / 100, 2) for i in range(0, 201)]
    train_cases = [r for r in obstruction.values() if r["layout"] in train]
    test_cases = [r for r in obstruction.values() if r["layout"] in test]
    # Optimize only the training layouts. Ties prefer the lower threshold, which
    # limits costly transfer branches when the score is indistinguishable.
    ranked = sorted((score(train_cases, transfer, t)[0], t) for t in candidates)
    train_mean, threshold = ranked[0]
    out = {
        "dataset": {
            "layouts": len(layouts), "tasks": len(obstruction),
            "train_layouts": sorted(train), "test_layouts": sorted(test),
            "train_tasks": len(train_cases), "test_tasks": len(test_cases),
            "cross_zone_solvable": len(transfer),
        },
        "selection": {"threshold": threshold, "training_mean_ratio": train_mean,
                      "candidate_count": len(candidates), "selection_rule": "minimum training mean makespan ratio, lower threshold on ties"},
        "train": metrics(train_cases, transfer, threshold),
        "test": metrics(test_cases, transfer, threshold),
        "all": metrics(list(obstruction.values()), transfer, threshold),
        "oracle_all": metrics(list(obstruction.values()), transfer, None),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "adaptive_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for c in obstruction.values():
        rb, mb = ratio_from("bfs", c, {}, transfer)
        ra, ma = adaptive(c, transfer, threshold)
        ro = None if rb is None else min(rb, ratio_from("transfer", c, {}, transfer)[0]) if c["status"] == "reassign_bound" else rb
        rows.append({"layout": c["layout"], "u": c["u"], "v": c["v"], "status": c["status"],
                     "split": "train" if c["layout"] in train else "test", "baseline": rb if rb is not None else "",
                     "adaptive": ra if ra is not None else "", "oracle": ro if ro is not None else "", "method": ma})
    with (OUT / "adaptive_cases.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: out[k] for k in ("selection", "train", "test", "all")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
