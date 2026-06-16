#!/usr/bin/env python3
"""Robustness checks for evidence-bounded hallucination metrics."""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values):
    values = [float(v) for v in values]
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values, iterations=10000, seed=19):
    values = [float(v) for v in values]
    rng = random.Random(seed)
    n = len(values)
    estimates = []
    for _ in range(iterations):
        estimates.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    estimates.sort()
    return estimates[int(0.025 * iterations)], estimates[int(0.975 * iterations)]


def cliff_delta(left, right):
    gt = lt = 0
    for a in left:
        for b in right:
            if a > b:
                gt += 1
            elif a < b:
                lt += 1
    return (gt - lt) / (len(left) * len(right)) if left and right else 0.0


def main():
    rows = read_csv(RESULTS / "hallucination_metrics.csv")
    by_key = {(r["model"], r["condition"], r["task_id"]): r for r in rows}
    task_ids = sorted({r["task_id"] for r in rows if r["model"] == "qwen2.5-coder:14b"})
    contrasts = [
        ("baseline_to_evidence_bounded", "baseline", "evidence_bounded"),
        ("no_api_to_evidence_bounded", "no_api_evidence", "evidence_bounded"),
        ("scope_rules_to_evidence_bounded", "scope_rules", "evidence_bounded"),
    ]
    metrics = [
        ("unsupported_any", "lower"),
        ("unsupported_workflow_step_rate", "lower"),
        ("unsupported_name", "lower"),
        ("name_token_f1", "higher"),
        ("description_token_f1", "higher"),
    ]
    out = []
    for contrast, left_cond, right_cond in contrasts:
        for metric, direction in metrics:
            left = []
            right = []
            diffs = []
            for task_id in task_ids:
                a = by_key.get(("qwen2.5-coder:14b", left_cond, task_id))
                b = by_key.get(("qwen2.5-coder:14b", right_cond, task_id))
                if not a or not b:
                    continue
                av = float(a[metric])
                bv = float(b[metric])
                left.append(av)
                right.append(bv)
                diffs.append(bv - av)
            low, high = bootstrap_ci(diffs)
            p_value = ""
            if wilcoxon is not None and any(abs(v) > 1e-12 for v in diffs):
                p_value = float(wilcoxon(diffs, zero_method="wilcox").pvalue)
            out.append({
                "contrast": contrast,
                "metric": metric,
                "n": len(diffs),
                "left_mean": round(mean(left), 4),
                "right_mean": round(mean(right), 4),
                "right_minus_left": round(mean(diffs), 4),
                "ci_low": round(low, 4),
                "ci_high": round(high, 4),
                "wilcoxon_p": f"{p_value:.6g}" if p_value != "" else "",
                "cliffs_delta_right_vs_left": round(cliff_delta(right, left), 4),
                "right_better": sum((d < 0 if direction == "lower" else d > 0) for d in diffs),
                "tie": sum(abs(d) < 1e-12 for d in diffs),
                "left_better": sum((d > 0 if direction == "lower" else d < 0) for d in diffs),
            })

    out_path = RESULTS / "robustness_paired_statistics.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)

    model_rows = [r for r in rows if r["condition"] == "evidence_bounded"]
    grouped = defaultdict(list)
    for row in model_rows:
        grouped[row["model"]].append(row)
    ranking = []
    for model, items in grouped.items():
        risk = mean([r["unsupported_any"] for r in items])
        recovery = mean([r["name_token_f1"] for r in items])
        ranking.append({
            "model": model,
            "n": len(items),
            "unsupported_any": round(risk, 4),
            "name_token_f1": round(recovery, 4),
            "risk_adjusted_score": round(recovery * (1 - risk), 4),
        })
    ranking.sort(key=lambda r: r["risk_adjusted_score"], reverse=True)
    rank_path = RESULTS / "risk_adjusted_model_ranking.csv"
    with rank_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranking[0].keys()))
        writer.writeheader()
        writer.writerows(ranking)

    with (RESULTS / "robustness_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "paired_statistics": str(out_path.relative_to(PROJECT)),
            "risk_adjusted_model_ranking": str(rank_path.relative_to(PROJECT)),
            "top_risk_adjusted_model": ranking[0],
        }, handle, indent=2)
    print(f"wrote {out_path} and {rank_path}")


if __name__ == "__main__":
    main()
