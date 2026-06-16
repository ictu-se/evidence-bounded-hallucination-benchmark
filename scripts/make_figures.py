#!/usr/bin/env python3
"""Create manuscript figures for the evidence-bounded hallucination study."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10.4, 2.8))
    ax.axis("off")
    labels = [
        "Checked\nuse-case tasks",
        "Evidence\nenvelope",
        "Prompt\nconditions",
        "Structured\npredictions",
        "Hallucination\nauditor",
        "Coverage-risk\nmetrics",
    ]
    x = np.linspace(0.06, 0.94, len(labels))
    colors = ["#4a72a0", "#6a8f5a", "#c78b46", "#8a6bb1", "#b65f5f", "#5e8791"]
    for i, (xi, label, color) in enumerate(zip(x, labels, colors)):
        ax.text(
            xi, 0.55, label, ha="center", va="center", fontsize=10, color="white",
            bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.05", facecolor=color, edgecolor="none"),
            transform=ax.transAxes,
        )
        if i < len(labels) - 1:
            ax.annotate(
                "", xy=(x[i + 1] - 0.065, 0.55), xytext=(xi + 0.065, 0.55),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#555555"),
                xycoords=ax.transAxes,
            )
    ax.set_title("Evidence-bounded hallucination benchmark pipeline", fontsize=13, pad=12)
    save(fig, "fig01_pipeline.pdf")


def fig_prompt_tradeoff(summary):
    rows = [r for r in summary if r["model"] == "qwen2.5-coder:14b"]
    order = ["no_api_evidence", "baseline", "scope_rules", "evidence_bounded"]
    labels = ["No API\nevidence", "Baseline", "Scope\nrules", "Evidence\nbounded"]
    rows = [next(r for r in rows if r["condition"] == cond) for cond in order]
    unsupported = np.array([float(r["unsupported_any"]) for r in rows])
    unsupported_low = np.array([float(r["unsupported_any_ci_low"]) for r in rows])
    unsupported_high = np.array([float(r["unsupported_any_ci_high"]) for r in rows])
    f1 = np.array([float(r["name_token_f1"]) for r in rows])
    f1_low = np.array([float(r["name_token_f1_ci_low"]) for r in rows])
    f1_high = np.array([float(r["name_token_f1_ci_high"]) for r in rows])
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.errorbar(
        x, unsupported, yerr=[unsupported - unsupported_low, unsupported_high - unsupported],
        marker="o", lw=2.2, capsize=4, color="#b65f5f", label="Unsupported-any rate",
    )
    ax.errorbar(
        x, f1, yerr=[f1 - f1_low, f1_high - f1],
        marker="s", lw=2.2, capsize=4, color="#4a72a0", label="Name token F1",
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Mean over tasks")
    ax.set_title("Evidence bounds reduce unsupported content without lowering name recovery")
    ax.grid(axis="y", color="#d9d9d9", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig02_prompt_tradeoff.pdf")


def fig_model_tradeoff(summary):
    rows = [r for r in summary if r["condition"] == "evidence_bounded"]
    rows = sorted(rows, key=lambda r: float(r["name_token_f1"]), reverse=True)
    labels = [r["model"].replace("qwen2.5-coder:", "Qwen Coder ").replace("qwen2.5:", "Qwen ").replace("llama3.2:", "Llama ") for r in rows]
    x = [float(r["unsupported_any"]) for r in rows]
    y = [float(r["name_token_f1"]) for r in rows]
    sizes = [70 + 120 * float(r["coverage"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.scatter(x, y, s=sizes, color="#4a72a0", alpha=0.82, edgecolor="white", linewidth=1.0)
    for xi, yi, label in zip(x, y, labels):
        ax.text(xi + 0.008, yi + 0.006, label, fontsize=8.5)
    ax.set_xlim(0.2, 0.82)
    ax.set_ylim(0.38, 0.70)
    ax.set_xlabel("Unsupported-any rate")
    ax.set_ylabel("Name token F1")
    ax.set_title("Coverage-risk tradeoff under the evidence-bounded prompt")
    ax.grid(color="#dddddd", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig03_model_tradeoff.pdf")


def fig_taxonomy(taxonomy):
    rows = sorted(taxonomy, key=lambda r: int(r["count"]))
    labels = [r["category"] for r in rows]
    values = [int(r["count"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    y = np.arange(len(rows))
    ax.barh(y, values, color="#6a8f5a", height=0.6)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlabel("Flagged instances")
    ax.set_title("Hallucination and unsupported-evidence taxonomy")
    ax.grid(axis="x", color="#d9d9d9", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for yi, value in zip(y, values):
        ax.text(value + max(values) * 0.015, yi, str(value), va="center", fontsize=9)
    save(fig, "fig04_taxonomy.pdf")


def fig_path_probe(path_rows):
    code_rates = [float(r["invented_code_path_rate"]) for r in path_rows]
    api_rates = [float(r["invented_api_path_rate"]) for r in path_rows]
    code_nonzero = sum(1 for v in code_rates if v > 0)
    api_nonzero = sum(1 for v in api_rates if v > 0)
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    labels = ["Code paths", "API paths"]
    means = [np.mean(code_rates), np.mean(api_rates)]
    nonzero = [code_nonzero, api_nonzero]
    ax.bar(labels, means, color=["#4a72a0", "#c78b46"], width=0.55)
    ax.set_ylim(0, max(0.08, max(means) * 1.8))
    ax.set_ylabel("Mean invented-path rate")
    ax.set_title("Candidate-constrained path hallucination remains rare")
    for i, (m, nz) in enumerate(zip(means, nonzero)):
        ax.text(i, m + 0.006, f"{m:.3f}\n{nz} tasks", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", color="#d9d9d9", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig05_path_probe.pdf")


def main():
    summary = read_csv(RESULTS / "hallucination_summary.csv")
    taxonomy = read_csv(RESULTS / "hallucination_taxonomy_counts.csv")
    path_rows = read_csv(RESULTS / "path_hallucination_metrics.csv")
    fig_pipeline()
    fig_prompt_tradeoff(summary)
    fig_model_tradeoff(summary)
    fig_taxonomy(taxonomy)
    fig_path_probe(path_rows)
    print(f"wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
