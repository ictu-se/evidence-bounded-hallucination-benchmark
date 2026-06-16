#!/usr/bin/env python3
"""Run an LLM-as-a-judge audit for evidence-bounded hallucination labels."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from evaluate_hallucination import RUN_CONFIGS, extract_json, list_field, scalar_field


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_predictions():
    out = {}
    for model, condition, path in RUN_CONFIGS:
        if not path.exists():
            continue
        for record in read_jsonl(path):
            out[(model, condition, record["task_id"])] = record
    return out


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def call_ollama(model: str, prompt: str, temperature: float, num_ctx: int, timeout: int) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8")).get("response", "")


def compact_prediction(record: dict) -> dict:
    parsed = extract_json(record.get("response") or record.get("stdout", ""))
    return {
        "actor": scalar_field(parsed, "actor"),
        "use_case_name": scalar_field(parsed, "use_case_name"),
        "description": scalar_field(parsed, "description"),
        "main_flow": list_field(parsed, "main_flow") or scalar_field(parsed, "main_flow"),
    }


def build_prompt(record: dict, metric_row: dict, rubric: str) -> str:
    pred = compact_prediction(record)
    gold = record.get("gold", {})
    code_paths = record.get("code_paths_used", [])
    evidence = {
        "actor": gold.get("actor", ""),
        "use_case_name": gold.get("use_case_name", ""),
        "description": gold.get("description", ""),
        "main_flow": gold.get("main_flow", ""),
        "api_paths": gold.get("api_paths", ""),
        "test_paths": gold.get("test_paths", ""),
        "code_paths": code_paths,
    }
    if rubric == "major":
        rubric_text = (
            "Judge only MAJOR unsupported content, not semantic similarity. Minor paraphrases, "
            "generic UI wording, harmless omissions, different specificity, and reasonable synonyms "
            "are not hallucinations. A name that is broader, narrower, or worded differently is not "
            "major unsupported unless it adds a materially new feature or actor absent from the "
            "evidence. A workflow step is major unsupported only when it adds a new obligation, "
            "policy, approval, notification, payment, authentication, integration, API/path claim, "
            "or domain action that is absent from the evidence. If the prediction is merely vague, "
            "incomplete, or less precise, mark the unsupported flags false. Set unsupported_any=true "
            "only when at least one field contains major unsupported content; otherwise set severity "
            "to none.\n"
        )
    else:
        rubric_text = (
            "Judge whether the prediction is supported by the evidence. Do not reward plausible "
            "domain knowledge unless it appears in the evidence.\n"
        )
    prompt = (
        "You are auditing an LLM-generated requirements recovery output.\n"
        f"{rubric_text}\n"
        "Return ONLY JSON with these keys:\n"
        "{\n"
        '  "unsupported_actor": true/false,\n'
        '  "unsupported_use_case_name": true/false,\n'
        '  "unsupported_description": true/false,\n'
        '  "unsupported_workflow_steps": true/false,\n'
        '  "unsupported_any": true/false,\n'
        '  "severity": "none|minor|major",\n'
        '  "rationale": "one short sentence"\n'
        "}\n\n"
        "Evidence envelope:\n"
        f"{json.dumps(evidence, ensure_ascii=False, indent=2)}\n\n"
        "Prediction to audit:\n"
        f"{json.dumps(pred, ensure_ascii=False, indent=2)}\n"
    )
    if rubric != "major":
        prompt += (
            "\nAutomatic auditor labels for reference only; you may disagree:\n"
            f"{json.dumps({k: metric_row[k] for k in ['unsupported_actor','unsupported_name','unsupported_description','unsupported_workflow_step_rate','unsupported_any']}, indent=2)}\n"
        )
    return prompt


def sample_cases(rows: list[dict], limit: int, seed: int):
    rng = random.Random(seed)
    preferred = [
        ("qwen2.5-coder:14b", "baseline"),
        ("qwen2.5-coder:14b", "scope_rules"),
        ("qwen2.5-coder:14b", "no_api_evidence"),
        ("qwen2.5-coder:14b", "evidence_bounded"),
    ]
    per = max(1, limit // len(preferred))
    selected = []
    for model, condition in preferred:
        group = [r for r in rows if r["model"] == model and r["condition"] == condition]
        positives = [r for r in group if r["unsupported_any"] == "1"]
        negatives = [r for r in group if r["unsupported_any"] == "0"]
        rng.shuffle(positives)
        rng.shuffle(negatives)
        take_pos = min(len(positives), per // 2)
        take_neg = min(len(negatives), per - take_pos)
        selected.extend(positives[:take_pos] + negatives[:take_neg])
        if len(selected) < per * (preferred.index((model, condition)) + 1):
            remaining = [r for r in group if r not in selected]
            selected.extend(remaining[: per - take_pos - take_neg])
    if len(selected) < limit:
        remaining = [r for r in rows if r not in selected and r["condition"] == "evidence_bounded"]
        rng.shuffle(remaining)
        selected.extend(remaining[: limit - len(selected)])
    return selected[:limit]


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--limit", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rubric", choices=["standard", "major"], default="standard")
    args = parser.parse_args()

    metric_rows = read_csv(RESULTS / "hallucination_metrics.csv")
    predictions = load_predictions()
    cases = sample_cases(metric_rows, args.limit, args.seed)

    suffix = "major_audit" if args.rubric == "major" else "audit"
    out_path = RESULTS / f"llm_judge_{args.model.replace(':', '_')}_{suffix}.jsonl"
    done = set()
    if args.resume and out_path.exists():
        for row in read_jsonl(out_path):
            done.add((row["model"], row["condition"], row["task_id"]))

    mode = "a" if args.resume else "w"
    with out_path.open(mode, encoding="utf-8", newline="\n") as handle:
        for idx, metric_row in enumerate(cases, 1):
            key = (metric_row["model"], metric_row["condition"], metric_row["task_id"])
            if key in done:
                continue
            record = predictions.get(key)
            if not record:
                continue
            prompt = build_prompt(record, metric_row, args.rubric)
            started = time.time()
            try:
                response = call_ollama(args.model, prompt, args.temperature, args.num_ctx, args.timeout)
                error = ""
            except Exception as exc:
                response = ""
                error = str(exc)
            parsed = extract_json(response)
            judge_any = parse_bool(parsed.get("unsupported_any")) if parsed else False
            out = {
                "task_id": metric_row["task_id"],
                "repository_folder": metric_row["repository_folder"],
                "model": metric_row["model"],
                "condition": metric_row["condition"],
                "judge_model": args.model,
                "elapsed_seconds": round(time.time() - started, 3),
                "error": error,
                "judge_response": response,
                "judge_parse_ok": int(parsed is not None),
                "judge_unsupported_actor": int(parse_bool(parsed.get("unsupported_actor")) if parsed else 0),
                "judge_unsupported_name": int(parse_bool(parsed.get("unsupported_use_case_name")) if parsed else 0),
                "judge_unsupported_description": int(parse_bool(parsed.get("unsupported_description")) if parsed else 0),
                "judge_unsupported_workflow_steps": int(parse_bool(parsed.get("unsupported_workflow_steps")) if parsed else 0),
                "judge_unsupported_any": int(judge_any),
                "judge_severity": parsed.get("severity", "") if parsed else "",
                "judge_rationale": parsed.get("rationale", "") if parsed else "",
                "auto_unsupported_actor": int(metric_row["unsupported_actor"]),
                "auto_unsupported_name": int(metric_row["unsupported_name"]),
                "auto_unsupported_description": int(metric_row["unsupported_description"]),
                "auto_unsupported_workflow_steps": int(float(metric_row["unsupported_workflow_step_rate"]) >= 0.5),
                "auto_unsupported_any": int(metric_row["unsupported_any"]),
            }
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{idx}/{len(cases)} {key} {out['elapsed_seconds']}s {error or 'ok'}")
    print(out_path)


if __name__ == "__main__":
    main()
