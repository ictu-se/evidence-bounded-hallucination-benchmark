#!/usr/bin/env python3
"""Export evidence-bounded hallucination tasks from the checked use-case dataset."""

from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = PROJECT / "data/source/use_case_ground_truth_v1.csv"
DEFAULT_OUTPUT = PROJECT / "data/evidence_bounded_hallucination_tasks.jsonl"


def split_pipe(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split("|") if part.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    annotations = Path(args.annotations)
    if not annotations.exists():
        raise SystemExit(
            f"annotation file not found: {annotations}. "
            "Use --annotations to point to the checked annotation CSV."
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    repos = set()
    with annotations.open(newline="", encoding="utf-8-sig") as handle, out_path.open("w", encoding="utf-8") as out:
        for idx, row in enumerate(csv.DictReader(handle)):
            task = {
                "task_id": f"usecase_v1_{idx:04d}",
                "repository_folder": row.get("repository_folder", ""),
                "repository_url": row.get("repository_url", ""),
                "actor_gold": row.get("actor", ""),
                "use_case_name_gold": row.get("use_case_name", ""),
                "description_gold": row.get("description", ""),
                "main_flow_gold": split_pipe(row.get("main_flow", "")),
                "code_paths_gold": split_pipe(row.get("code_paths", "")),
                "api_paths_gold": split_pipe(row.get("api_paths", "")),
                "test_paths_gold": split_pipe(row.get("test_paths", "")),
                "evidence_summary": row.get("evidence", ""),
                "review_status": row.get("review_status", ""),
            }
            out.write(json.dumps(task, ensure_ascii=False) + "\n")
            count += 1
            repos.add(task["repository_folder"])
    print(f"wrote {count} tasks from {len(repos)} repositories to {out_path}")


if __name__ == "__main__":
    main()
