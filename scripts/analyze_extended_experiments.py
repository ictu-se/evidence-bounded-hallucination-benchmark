#!/usr/bin/env python3
"""Analyze extended hallucination experiments."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from evaluate_hallucination import (
    PREDICTIONS,
    PROJECT,
    bootstrap_ci,
    evaluate_prediction,
    load_gold,
    mean,
    read_jsonl,
    write_csv,
)


RESULTS = PROJECT / "results"
EXTENDED = RESULTS / "extended_predictions"


EXISTING_ABLATIONS = [
    ("qwen2.5-coder:14b", "full_evidence", PREDICTIONS / "qwen2.5-coder_14b__evidence_bounded.jsonl"),
    ("qwen2.5-coder:14b", "code_api_test", PREDICTIONS / "qwen2.5-coder_14b__code_api_test.jsonl"),
    ("qwen2.5-coder:14b", "code_api_no_test", PREDICTIONS / "qwen2.5-coder_14b__code_api_no_test.jsonl"),
    ("qwen2.5-coder:14b", "code_test_no_api", PREDICTIONS / "qwen2.5-coder_14b__code_test_no_api.jsonl"),
    ("qwen2.5-coder:14b", "api_only", PREDICTIONS / "qwen2.5-coder_14b__api_only.jsonl"),
]


def summarize(rows: list[dict], group_keys: list[str]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    metrics = [
        "parse_ok",
        "coverage",
        "unsupported_any",
        "unsupported_actor",
        "unsupported_name",
        "unsupported_description",
        "unsupported_workflow_step_rate",
        "name_token_f1",
        "description_token_f1",
    ]
    out = []
    for key, items in sorted(groups.items()):
        summary = {k: v for k, v in zip(group_keys, key)}
        summary["n"] = len(items)
        for metric in metrics:
            vals = [float(item[metric]) for item in items]
            low, high = bootstrap_ci(vals, iterations=2000)
            summary[metric] = round(mean(vals), 4)
            summary[f"{metric}_ci_low"] = round(low, 4)
            summary[f"{metric}_ci_high"] = round(high, 4)
        summary["risk_adjusted_name_f1"] = round(summary["name_token_f1"] * (1 - summary["unsupported_any"]), 4)
        out.append(summary)
    return out


def evaluate_existing_ablations(gold: dict[str, dict]) -> list[dict]:
    rows = []
    for model, condition, path in EXISTING_ABLATIONS:
        if not path.exists():
            continue
        for record in read_jsonl(path):
            task_id = record.get("task_id", "")
            if task_id in gold:
                row = evaluate_prediction(record, model, condition, gold[task_id])
                row["experiment_family"] = "evidence_ablation"
                rows.append(row)
    return rows


def evaluate_extended_predictions(gold: dict[str, dict]) -> list[dict]:
    rows = []
    for path in sorted(EXTENDED.glob("*.jsonl")):
        condition = path.stem.split("__", 1)[1]
        for record in read_jsonl(path):
            task_id = record.get("task_id", "")
            if task_id in gold:
                row = evaluate_prediction(record, record.get("model", "qwen2.5-coder:14b"), condition, gold[task_id])
                if condition.startswith("distractor_"):
                    family = "distractor"
                elif condition.startswith("constraint_"):
                    family = "output_constraint"
                elif condition.startswith("ablation_"):
                    family = "evidence_ablation"
                else:
                    family = "extended"
                row["experiment_family"] = family
                row["distractor_task_id"] = record.get("distractor_task_id", "")
                rows.append(row)
    return rows


def task_type(name: str, description: str) -> str:
    text = f"{name} {description}".lower()
    patterns = [
        ("authentication", r"\blogin\b|\bauthenticat|\baccess role"),
        ("search_view", r"\bsearch\b|\bview\b|\bbrowse\b|\blist\b|\bdisplay\b|\bprint\b"),
        ("create_update_delete", r"\bmanage\b|\bcreate\b|\badd\b|\bupdate\b|\bedit\b|\bdelete\b|\bremove\b"),
        ("allocation", r"\ballocat|\bassign|\benroll|\bissue\b"),
        ("payment_fee", r"\bpayment\b|\bfee\b|\bprice\b|\btransaction\b|\bincome\b|\bexpense\b"),
        ("upload_media", r"\bupload\b|\bvideo\b|\bresource\b|\bfile\b|\bsubtitle\b"),
        ("assessment", r"\bscore\b|\bmark\b|\bgrade\b|\bexam\b|\bquiz\b|\bhomework\b|\bassignment\b"),
    ]
    for label, pattern in patterns:
        if re.search(pattern, text):
            return label
    return "other"


def difficulty_rows(rows: list[dict], gold: dict[str, dict]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    base = [r for r in rows if r["condition"] == "full_evidence"]
    by_repo = summarize(base, ["repository_folder"])
    for row in base:
        g = gold[row["task_id"]]
        row["actor_group"] = g["actor"].lower().strip() or "unknown"
        row["task_type"] = task_type(g["use_case_name"], g["description"])
        row["has_tests"] = "yes" if g["test_paths"] else "no"
        row["api_path_bucket"] = "0" if not g["api_paths"] else "1" if len(g["api_paths"]) == 1 else "2-3" if len(g["api_paths"]) <= 3 else "4+"
        row["code_path_bucket"] = "1" if len(g["code_paths"]) <= 1 else "2-3" if len(g["code_paths"]) <= 3 else "4+"
    by_actor = summarize(base, ["actor_group"])
    by_type = summarize(base, ["task_type"])
    by_evidence = summarize(base, ["has_tests", "api_path_bucket", "code_path_bucket"])
    return by_repo, by_actor, by_type, by_evidence


def paired_condition_deltas(rows: list[dict], family: str, baseline_condition: str) -> list[dict]:
    subset = [r for r in rows if r["experiment_family"] == family]
    by_key = {(r["condition"], r["task_id"]): r for r in subset}
    conditions = sorted({r["condition"] for r in subset if r["condition"] != baseline_condition})
    out = []
    for condition in conditions:
        task_ids = sorted({r["task_id"] for r in subset if r["condition"] in {baseline_condition, condition}})
        for metric in ["unsupported_any", "unsupported_workflow_step_rate", "name_token_f1", "description_token_f1"]:
            diffs = []
            for task_id in task_ids:
                base = by_key.get((baseline_condition, task_id))
                other = by_key.get((condition, task_id))
                if base and other:
                    diffs.append(float(other[metric]) - float(base[metric]))
            if diffs:
                low, high = bootstrap_ci(diffs, iterations=2000)
                out.append({
                    "family": family,
                    "baseline_condition": baseline_condition,
                    "condition": condition,
                    "metric": metric,
                    "n": len(diffs),
                    "condition_minus_baseline": round(mean(diffs), 4),
                    "ci_low": round(low, 4),
                    "ci_high": round(high, 4),
                })
    return out


def main():
    gold = load_gold()
    rows = evaluate_existing_ablations(gold)
    rows.extend(evaluate_extended_predictions(gold))
    summary = summarize(rows, ["experiment_family", "condition"])
    write_csv(RESULTS / "extended_experiment_metrics.csv", rows)
    write_csv(RESULTS / "extended_experiment_summary.csv", summary)
    write_csv(RESULTS / "extended_experiment_deltas.csv", (
        paired_condition_deltas(rows, "evidence_ablation", "full_evidence")
        + paired_condition_deltas(rows, "distractor", "distractor_api")
        + paired_condition_deltas(rows, "output_constraint", "constraint_cited_fields")
    ))
    by_repo, by_actor, by_type, by_evidence = difficulty_rows(rows, gold)
    write_csv(RESULTS / "difficulty_by_repository.csv", by_repo)
    write_csv(RESULTS / "difficulty_by_actor.csv", by_actor)
    write_csv(RESULTS / "difficulty_by_task_type.csv", by_type)
    write_csv(RESULTS / "difficulty_by_evidence_shape.csv", by_evidence)
    with (RESULTS / "extended_experiment_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "rows": len(rows),
            "families": sorted({r["experiment_family"] for r in rows}),
            "conditions": sorted({r["condition"] for r in rows}),
        }, handle, indent=2)
    print(f"wrote {len(rows)} extended experiment rows")


if __name__ == "__main__":
    main()
