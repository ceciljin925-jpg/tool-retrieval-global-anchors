#!/usr/bin/env python3
"""
Recompute retrieval-space geometry, hubness, cosine intruder margin, and
mean first-gold rank diagnostics (Table 7 & Section 6.1) directly from
saved per-query predictions.json files.

Usage:
    python verify_geometry_diagnostics.py --eval-root <path/to/evaluation_batch01/evaluations> [--out-csv summary.csv]
"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np


def analyze_predictions(pred_path: Path) -> dict:
    data = json.loads(pred_path.read_text(encoding="utf-8"))
    top5_counter = Counter()
    gold_scores = []
    max_neg_scores = []
    margins = []
    first_gold_ranks = []
    for row in data:
        pos_set = set(row["positives"])
        top50 = row["top50"]
        scores = row["scores"]
        for tool_id in top50[:5]:
            top5_counter[tool_id] += 1
        g_scores = [p["score"] for p in row["positive_ranks"]]
        g_ranks = [p["rank"] for p in row["positive_ranks"]]
        mean_gold = float(np.mean(g_scores))
        gold_scores.append(mean_gold)
        first_gold_ranks.append(int(np.min(g_ranks)))
        neg_scores = [s for t, s in zip(top50, scores) if t not in pos_set]
        if neg_scores:
            top1_neg = float(neg_scores[0])
            max_neg_scores.append(top1_neg)
            margins.append(mean_gold - top1_neg)
    total_slots = sum(top5_counter.values())
    top10_share = sum(c for _, c in top5_counter.most_common(10)) / total_slots * 100.0
    probs = np.array(list(top5_counter.values()), dtype=float) / total_slots
    eff_top5 = math.exp(-float(np.sum(probs * np.log(probs))))
    return {
        "unique_top5": len(top5_counter),
        "eff_top5_exp_entropy": eff_top5,
        "top10_hub_share_pct": top10_share,
        "mean_gold_cosine": float(np.mean(gold_scores)),
        "mean_top1_nongold_cosine": float(np.mean(max_neg_scores)),
        "mean_gold_minus_nongold_margin": float(np.mean(margins)),
        "median_first_gold_rank": float(np.median(first_gold_ranks)),
        "mean_first_gold_rank": float(np.mean(first_gold_ranks)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=["toucan_mcp_pooled", "livemcpbench_pooled", "legacy_observed_test"])
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    all_rows = []
    for ds in args.datasets:
        ds_dir = args.eval_root / ds
        if not ds_dir.exists():
            continue
        groups = {}
        for subdir in sorted(ds_dir.iterdir()):
            if not subdir.is_dir():
                continue
            pred_path = subdir / "attempt_01" / "predictions.json"
            if not pred_path.exists():
                cands = list(subdir.rglob("predictions.json"))
                if not cands:
                    continue
                pred_path = cands[0]
            m = re.match(r"(.+)_s(4[2-6])$", subdir.name)
            group, seed = (m.group(1), int(m.group(2))) if m else (subdir.name, 0)
            stats = analyze_predictions(pred_path)
            stats.update({"dataset": ds, "condition": group, "seed": seed})
            groups.setdefault(group, []).append(stats)
            all_rows.append(stats)

        print(f"\n=== {ds} ===")
        for group, items in sorted(groups.items()):
            eff = np.mean([x["eff_top5_exp_entropy"] for x in items])
            hub = np.mean([x["top10_hub_share_pct"] for x in items])
            gc = np.mean([x["mean_gold_cosine"] for x in items])
            nc = np.mean([x["mean_top1_nongold_cosine"] for x in items])
            mg = np.mean([x["mean_gold_minus_nongold_margin"] for x in items])
            rk = np.mean([x["mean_first_gold_rank"] for x in items])
            print(f"{group:<30} n={len(items)} effT5={eff:7.1f} hub10={hub:5.2f}% gold={gc:.3f} neg1={nc:.3f} margin={mg:+.4f} meanRk={rk:6.1f}")

    if args.out_csv and all_rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nWrote {len(all_rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
