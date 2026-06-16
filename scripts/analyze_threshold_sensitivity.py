#!/usr/bin/env python3
"""Threshold sensitivity checks for automatic unsupported-content labels."""

from __future__ import annotations

import csv
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    rows = [r for r in read_csv(RESULTS / "hallucination_metrics.csv") if r["model"] == "qwen2.5-coder:14b"]
    configs = [
        ("lenient", 0.25, 0.15, 0.60),
        ("default_like", 0.34, 0.20, 0.50),
        ("strict", 0.45, 0.25, 0.40),
    ]
    out = []
    for label, name_thr, desc_thr, step_thr in configs:
        by_condition = {}
        for condition in ["no_api_evidence", "baseline", "scope_rules", "evidence_bounded"]:
            group = [r for r in rows if r["condition"] == condition]
            flags = []
            for r in group:
                unsupported_name = float(r["name_token_f1"]) < name_thr and float(r["evidence_overlap_name"]) < 0.5
                unsupported_desc = float(r["description_token_f1"]) < desc_thr and float(r["evidence_overlap_description"]) < 0.5
                unsupported_actor = int(r["unsupported_actor"]) == 1
                unsupported_steps = float(r["unsupported_workflow_step_rate"]) >= step_thr
                flags.append(int(unsupported_actor or unsupported_name or unsupported_desc or unsupported_steps))
            by_condition[condition] = mean(flags)
            out.append({
                "sensitivity": label,
                "condition": condition,
                "name_threshold": name_thr,
                "description_threshold": desc_thr,
                "step_rate_threshold": step_thr,
                "unsupported_any": round(by_condition[condition], 4),
            })
        out.append({
            "sensitivity": label,
            "condition": "baseline_minus_evidence_bounded",
            "name_threshold": name_thr,
            "description_threshold": desc_thr,
            "step_rate_threshold": step_thr,
            "unsupported_any": round(by_condition["baseline"] - by_condition["evidence_bounded"], 4),
        })
        out.append({
            "sensitivity": label,
            "condition": "no_api_minus_evidence_bounded",
            "name_threshold": name_thr,
            "description_threshold": desc_thr,
            "step_rate_threshold": step_thr,
            "unsupported_any": round(by_condition["no_api_evidence"] - by_condition["evidence_bounded"], 4),
        })
    path = RESULTS / "threshold_sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print(path)


if __name__ == "__main__":
    main()
