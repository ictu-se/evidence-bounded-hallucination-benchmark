#!/usr/bin/env python3
"""Analyze LLM-as-a-judge agreement with the automatic hallucination auditor."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def safe_div(a, b):
    return a / b if b else 0.0


def binary_scores(auto, judge):
    tp = sum(1 for a, j in zip(auto, judge) if a == 1 and j == 1)
    tn = sum(1 for a, j in zip(auto, judge) if a == 0 and j == 0)
    fp = sum(1 for a, j in zip(auto, judge) if a == 1 and j == 0)
    fn = sum(1 for a, j in zip(auto, judge) if a == 0 and j == 1)
    n = tp + tn + fp + fn
    acc = safe_div(tp + tn, n)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    p_auto = safe_div(tp + fp, n)
    p_judge = safe_div(tp + fn, n)
    pe = p_auto * p_judge + (1 - p_auto) * (1 - p_judge)
    kappa = safe_div(acc - pe, 1 - pe)
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision_auto_vs_judge": round(precision, 4),
        "recall_auto_vs_judge": round(recall, 4),
        "f1_auto_vs_judge": round(f1, 4),
        "cohen_kappa": round(kappa, 4),
        "auto_positive_rate": round(p_auto, 4),
        "judge_positive_rate": round(p_judge, 4),
    }


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-file", default=str(RESULTS / "llm_judge_qwen2.5_3b_audit.jsonl"))
    parser.add_argument("--prefix", default="llm_judge")
    parser.add_argument("--any-mode", choices=["derived", "reported"], default="derived")
    args = parser.parse_args()

    judge_path = Path(args.judge_file)
    rows = list(read_jsonl(judge_path))
    for row in rows:
        row["judge_unsupported_any_reported"] = int(row["judge_unsupported_any"])
        row["judge_unsupported_any_derived"] = int(
            row["judge_unsupported_actor"]
            or row["judge_unsupported_name"]
            or row["judge_unsupported_description"]
            or row["judge_unsupported_workflow_steps"]
        )

    metrics = [
        ("unsupported_any", "auto_unsupported_any", "judge_unsupported_any_reported" if args.any_mode == "reported" else "judge_unsupported_any_derived"),
        ("unsupported_actor", "auto_unsupported_actor", "judge_unsupported_actor"),
        ("unsupported_name", "auto_unsupported_name", "judge_unsupported_name"),
        ("unsupported_description", "auto_unsupported_description", "judge_unsupported_description"),
        ("unsupported_workflow_steps", "auto_unsupported_workflow_steps", "judge_unsupported_workflow_steps"),
    ]
    agreement = []
    for label, auto_key, judge_key in metrics:
        auto = [int(r[auto_key]) for r in rows if int(r["judge_parse_ok"])]
        judge = [int(r[judge_key]) for r in rows if int(r["judge_parse_ok"])]
        item = {"metric": label}
        item.update(binary_scores(auto, judge))
        agreement.append(item)

    by_condition = []
    groups = defaultdict(list)
    any_key = "judge_unsupported_any_reported" if args.any_mode == "reported" else "judge_unsupported_any_derived"
    for row in rows:
        groups[row["condition"]].append(row)
    for condition, items in sorted(groups.items()):
        by_condition.append({
            "condition": condition,
            "n": len(items),
            "auto_unsupported_any": round(sum(int(r["auto_unsupported_any"]) for r in items) / len(items), 4),
            "judge_unsupported_any": round(sum(int(r[any_key]) for r in items) / len(items), 4),
            "judge_major_rate": round(sum(1 for r in items if str(r["judge_severity"]).lower() == "major") / len(items), 4),
            "judge_minor_rate": round(sum(1 for r in items if str(r["judge_severity"]).lower() == "minor") / len(items), 4),
        })

    write_csv(RESULTS / f"{args.prefix}_agreement.csv", agreement)
    write_csv(RESULTS / f"{args.prefix}_by_condition.csv", by_condition)
    with (RESULTS / f"{args.prefix}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "judge_model": rows[0]["judge_model"] if rows else "",
            "n": len(rows),
            "parse_ok": sum(int(r["judge_parse_ok"]) for r in rows),
            "agreement": agreement,
            "by_condition": by_condition,
        }, handle, indent=2)
    print("wrote LLM judge agreement summaries")


if __name__ == "__main__":
    main()
