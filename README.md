# Evidence-Bounded Hallucination Benchmark

Replication package for the study on evidence-bounded hallucination in repository-level requirements recovery.

## Contents

- `data/`: checked benchmark task export and hallucination taxonomy.
- `results/predictions/`: raw model outputs for the primary prompt, model-family, path-probe, and evidence-ablation experiments.
- `results/extended_predictions/`: raw outputs for distractor, constraint, and additional ablation experiments.
- `results/`: derived metric tables, robustness checks, threshold sensitivity, and LLM-judge audit summaries.
- `figures/`: generated manuscript figures.
- `scripts/`: evaluators, analysis scripts, optional prompt runners, and figure-generation scripts.

The manuscript source and journal template are intentionally excluded from this replication repository.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The analysis scripts use the Python standard library plus `matplotlib`, `numpy`, and `scipy`.

## Reproduce The Reported Results

Run these commands from the repository root:

```bash
python3 scripts/evaluate_hallucination.py
python3 scripts/analyze_robustness.py
python3 scripts/analyze_threshold_sensitivity.py
python3 scripts/analyze_extended_experiments.py
python3 scripts/analyze_llm_judge.py --judge-file results/llm_judge_qwen2.5-coder_32b_major_audit.jsonl --prefix llm_judge_32b_major --any-mode derived
python3 scripts/analyze_judge_condition_deltas.py --judge-file results/llm_judge_qwen2.5-coder_32b_major_audit.jsonl --output results/llm_judge_32b_major_condition_deltas.csv
python3 scripts/make_figures.py
python3 scripts/make_extended_figures.py
```

The included raw outputs are sufficient to regenerate the derived CSV, JSON, and PDF outputs used in the paper.

## Optional Experiment Reruns

The prompt-runner scripts can rerun model generation or LLM-judge auditing against a local Ollama server:

```bash
python3 scripts/run_extended_prompt_experiments.py --model qwen2.5-coder:14b
python3 scripts/run_llm_judge.py --model qwen2.5-coder:32b --rubric major --limit 240
```

These commands are optional; the repository already includes the outputs used for the reported analyses.

## Task Export

The checked task export is provided in `data/evidence_bounded_hallucination_tasks.jsonl`. To rebuild it from a checked annotation CSV, run:

```bash
python3 scripts/build_hallucination_tasks.py --annotations data/source/use_case_ground_truth_v1.csv
```

The source annotation CSV is not required for reproducing the reported results because the task export is included.
