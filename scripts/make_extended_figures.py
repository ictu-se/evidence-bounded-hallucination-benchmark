#!/usr/bin/env python3
"""Create figures for the extended experiments."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def savefig(name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES / name, bbox_inches="tight")
    plt.close()


def barh(labels, values, title, xlabel, path, color="#4c78a8"):
    plt.figure(figsize=(7.2, 4.2))
    y = range(len(labels))
    plt.barh(y, values, color=color)
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.xlabel(xlabel)
    plt.title(title)
    for i, value in enumerate(values):
        plt.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=9)
    plt.xlim(0, max(values + [0.1]) * 1.2)
    savefig(path)


def main():
    summary = read_csv(RESULTS / "extended_experiment_summary.csv")

    labels = {
        "full_evidence": "Full evidence",
        "code_api_test": "Code+API+tests",
        "code_api_no_test": "Code+API",
        "code_test_no_api": "Code+tests",
        "api_only": "API only",
        "ablation_paths_only": "Paths only",
        "ablation_summary_only": "Summary only",
    }
    rows = [r for r in summary if r["experiment_family"] == "evidence_ablation" and r["condition"] in labels]
    order = ["full_evidence", "code_api_test", "code_api_no_test", "api_only", "ablation_paths_only", "ablation_summary_only", "code_test_no_api"]
    rows = sorted(rows, key=lambda r: order.index(r["condition"]))
    barh([labels[r["condition"]] for r in rows], [float(r["unsupported_any"]) for r in rows],
         "Evidence ablation", "Unsupported-any rate", "fig06_evidence_ablation.pdf", "#4c78a8")

    labels = {
        "full_evidence": "Clean full evidence",
        "distractor_api": "API distractors",
        "distractor_semantic": "Semantic distractors",
        "distractor_mixed": "Mixed distractors",
    }
    rows = [r for r in summary if r["condition"] in labels]
    order = ["full_evidence", "distractor_api", "distractor_semantic", "distractor_mixed"]
    rows = sorted(rows, key=lambda r: order.index(r["condition"]))
    barh([labels[r["condition"]] for r in rows], [float(r["unsupported_any"]) for r in rows],
         "Distractor evidence", "Unsupported-any rate", "fig07_distractor_evidence.pdf", "#f58518")

    labels = {
        "full_evidence": "Standard evidence-bounded",
        "constraint_cited_fields": "Field citations",
        "constraint_step_citations": "Step citations",
        "constraint_uncertainty": "Uncertainty option",
    }
    rows = [r for r in summary if r["condition"] in labels]
    order = ["full_evidence", "constraint_cited_fields", "constraint_step_citations", "constraint_uncertainty"]
    rows = sorted(rows, key=lambda r: order.index(r["condition"]))
    barh([labels[r["condition"]] for r in rows], [float(r["unsupported_any"]) for r in rows],
         "Output constraints", "Unsupported-any rate", "fig08_output_constraints.pdf", "#54a24b")

    difficulty = read_csv(RESULTS / "difficulty_by_task_type.csv")
    difficulty = sorted(difficulty, key=lambda r: float(r["unsupported_any"]), reverse=True)
    barh([r["task_type"].replace("_", " ") for r in difficulty], [float(r["unsupported_any"]) for r in difficulty],
         "Task difficulty by use-case type", "Unsupported-any rate", "fig09_task_difficulty.pdf", "#b279a2")

    print("wrote extended figures")


if __name__ == "__main__":
    main()
