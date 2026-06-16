#!/usr/bin/env python3
"""Condition-level deltas for the LLM judge audit sample."""

from __future__ import annotations

import csv
import json
import argparse
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-file", default=str(RESULTS / "llm_judge_qwen2.5_3b_major_audit.jsonl"))
    parser.add_argument("--output", default=str(RESULTS / "llm_judge_major_condition_deltas.csv"))
    args = parser.parse_args()

    rows = list(read_jsonl(Path(args.judge_file)))
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"]].append(int(row["judge_unsupported_any"]))
    baseline = mean(groups["baseline"])
    evidence = mean(groups["evidence_bounded"])
    no_api = mean(groups["no_api_evidence"])
    scope = mean(groups["scope_rules"])
    out = [
        {"contrast": "baseline_minus_evidence_bounded", "left": "baseline", "right": "evidence_bounded", "delta_left_minus_right": round(baseline - evidence, 4)},
        {"contrast": "no_api_minus_evidence_bounded", "left": "no_api_evidence", "right": "evidence_bounded", "delta_left_minus_right": round(no_api - evidence, 4)},
        {"contrast": "scope_rules_minus_evidence_bounded", "left": "scope_rules", "right": "evidence_bounded", "delta_left_minus_right": round(scope - evidence, 4)},
    ]
    path = Path(args.output)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print(path)


if __name__ == "__main__":
    main()
