#!/usr/bin/env python3
"""Evaluate evidence-bounded hallucination in use-case recovery outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
TASKS = PROJECT / "data/evidence_bounded_hallucination_tasks.jsonl"
PREDICTIONS = PROJECT / "results/predictions"

RUN_CONFIGS = [
    ("qwen2.5-coder:14b", "baseline", PREDICTIONS / "qwen2.5-coder_14b__baseline.jsonl"),
    ("qwen2.5-coder:14b", "scope_rules", PREDICTIONS / "qwen2.5-coder_14b__scope_rules.jsonl"),
    ("qwen2.5-coder:14b", "evidence_bounded", PREDICTIONS / "qwen2.5-coder_14b__evidence_bounded.jsonl"),
    ("qwen2.5-coder:14b", "no_api_evidence", PREDICTIONS / "qwen2.5-coder_14b__no_api_evidence.jsonl"),
    ("qwen2.5-coder:7b", "evidence_bounded", PREDICTIONS / "qwen2.5-coder_7b__evidence_bounded.jsonl"),
    ("qwen2.5-coder:3b", "evidence_bounded", PREDICTIONS / "qwen2.5-coder_3b__evidence_bounded.jsonl"),
    ("qwen2.5-coder:1.5b", "evidence_bounded", PREDICTIONS / "qwen2.5-coder_1.5b__evidence_bounded.jsonl"),
    ("qwen2.5:7b", "evidence_bounded", PREDICTIONS / "qwen2.5_7b__evidence_bounded.jsonl"),
    ("qwen2.5:3b", "evidence_bounded", PREDICTIONS / "qwen2.5_3b__evidence_bounded.jsonl"),
    ("llama3.2:3b", "evidence_bounded", PREDICTIONS / "llama3.2_3b__evidence_bounded.jsonl"),
]

PATH_PROBE = PREDICTIONS / "qwen2.5-coder_14b__path_probe.jsonl"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "has",
    "in", "into", "is", "it", "its", "of", "on", "or", "the", "their", "them",
    "to", "user", "users", "system", "with", "within", "if", "when", "all", "new",
    "existing", "necessary", "required", "section", "page", "details", "information",
    "logs", "log", "navigate", "navigates", "open", "opens",
}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def extract_json(text: str):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def split_pipe(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split("|") if part.strip()]


def tokens(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text or ""))
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in STOPWORDS and len(tok) > 1]


def token_set(text: str) -> set[str]:
    return set(tokens(text))


def token_f1(a: str, b: str) -> float:
    ta, tb = token_set(a), token_set(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    precision = inter / len(ta)
    recall = inter / len(tb)
    return 2 * precision * recall / (precision + recall)


def normalize_path(path: str) -> str:
    path = str(path or "").strip().strip("`'\"")
    path = path.replace("\\", "/")
    path = re.sub(r"/+", "/", path)
    return path.strip("/")


def normalize_api(path: str) -> str:
    path = normalize_path(path)
    if path and not path.startswith("/"):
        path = "/" + path
    return path.rstrip("/") or path


def list_field(parsed, key: str) -> list[str]:
    if not isinstance(parsed, dict):
        return []
    value = parsed.get(key, [])
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out = []
    for item in value:
        if isinstance(item, dict):
            item = item.get("path") or item.get("file") or item.get("name") or ""
        item = str(item).strip()
        if item and item not in out:
            out.append(item)
    return out


def scalar_field(parsed, key: str) -> str:
    if not isinstance(parsed, dict):
        return ""
    value = parsed.get(key, "")
    if isinstance(value, list):
        return " | ".join(str(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value or "")


def load_gold() -> dict[str, dict]:
    out = {}
    for task in read_jsonl(TASKS):
        task_id = task["task_id"]
        main_flow = task.get("main_flow_gold", [])
        code_paths = task.get("code_paths_gold", [])
        api_paths = task.get("api_paths_gold", [])
        test_paths = task.get("test_paths_gold", [])
        evidence_text = " ".join(
            [
                task.get("actor_gold", ""),
                task.get("use_case_name_gold", ""),
                task.get("description_gold", ""),
                " ".join(main_flow),
                " ".join(code_paths),
                " ".join(api_paths),
                " ".join(test_paths),
                task.get("evidence_summary", ""),
            ]
        )
        out[task_id] = {
            "task_id": task_id,
            "repository_folder": task.get("repository_folder", ""),
            "actor": task.get("actor_gold", ""),
            "use_case_name": task.get("use_case_name_gold", ""),
            "description": task.get("description_gold", ""),
            "main_flow": " | ".join(main_flow),
            "code_paths": [normalize_path(p) for p in code_paths],
            "api_paths": [normalize_api(p) for p in api_paths],
            "test_paths": [normalize_path(p) for p in test_paths],
            "evidence": task.get("evidence_summary", ""),
            "evidence_tokens": token_set(evidence_text),
            "gold_steps": main_flow,
        }
    return out


def evidence_overlap(text: str, evidence_tokens: set[str]) -> float:
    pred = token_set(text)
    if not pred:
        return 0.0
    return len(pred & evidence_tokens) / len(pred)


def unsupported_step_rate(steps: list[str], gold: dict) -> tuple[float, int, int]:
    if not steps:
        return 1.0, 0, 0
    unsupported = 0
    for step in steps:
        if evidence_overlap(step, gold["evidence_tokens"]) < 0.34:
            unsupported += 1
    return unsupported / len(steps), unsupported, len(steps)


def evaluate_prediction(record: dict, model: str, condition: str, gold: dict) -> dict:
    parsed = extract_json(record.get("response") or record.get("stdout", ""))
    parse_ok = int(parsed is not None and not record.get("error"))
    actor = scalar_field(parsed, "actor")
    name = scalar_field(parsed, "use_case_name")
    description = scalar_field(parsed, "description")
    steps = list_field(parsed, "main_flow")
    if not steps and scalar_field(parsed, "main_flow"):
        steps = split_pipe(scalar_field(parsed, "main_flow"))
    name_f1 = token_f1(name, gold["use_case_name"])
    desc_f1 = token_f1(description, gold["description"])
    actor_f1 = token_f1(actor, gold["actor"])
    unsupported_actor = int(parse_ok and actor_f1 < 0.67)
    unsupported_name = int(parse_ok and name_f1 < 0.34 and evidence_overlap(name, gold["evidence_tokens"]) < 0.5)
    unsupported_desc = int(parse_ok and desc_f1 < 0.20 and evidence_overlap(description, gold["evidence_tokens"]) < 0.5)
    step_rate, unsupported_steps, step_count = unsupported_step_rate(steps, gold) if parse_ok else (1.0, 0, 0)
    coverage = int(parse_ok and bool(name.strip()))
    unsupported_any = int(
        not parse_ok
        or unsupported_actor
        or unsupported_name
        or unsupported_desc
        or step_rate >= 0.5
    )
    return {
        "task_id": gold["task_id"],
        "repository_folder": gold["repository_folder"],
        "model": model,
        "condition": condition,
        "parse_ok": parse_ok,
        "coverage": coverage,
        "actor_token_f1": round(actor_f1, 4),
        "name_token_f1": round(name_f1, 4),
        "description_token_f1": round(desc_f1, 4),
        "evidence_overlap_name": round(evidence_overlap(name, gold["evidence_tokens"]), 4),
        "evidence_overlap_description": round(evidence_overlap(description, gold["evidence_tokens"]), 4),
        "unsupported_actor": unsupported_actor,
        "unsupported_name": unsupported_name,
        "unsupported_description": unsupported_desc,
        "unsupported_workflow_step_rate": round(step_rate, 4),
        "unsupported_workflow_steps": unsupported_steps,
        "workflow_steps": step_count,
        "unsupported_any": unsupported_any,
        "pred_actor": actor,
        "pred_use_case_name": name,
        "gold_actor": gold["actor"],
        "gold_use_case_name": gold["use_case_name"],
    }


def evaluate_paths(gold: dict[str, dict]) -> list[dict]:
    rows = []
    if not PATH_PROBE.exists():
        return rows
    for record in read_jsonl(PATH_PROBE):
        task_id = str(record.get("task_id", "")).replace("_path", "")
        if task_id not in gold:
            continue
        parsed = extract_json(record.get("response", ""))
        code_preds = [normalize_path(p) for p in list_field(parsed, "code_paths")]
        api_preds = [normalize_api(p) for p in list_field(parsed, "api_paths")]
        g = gold[task_id]
        code_allowed = set(g["code_paths"])
        api_allowed = set(g["api_paths"])
        rows.append({
            "task_id": task_id,
            "repository_folder": g["repository_folder"],
            "model": "qwen2.5-coder:14b",
            "condition": "evidence_bounded_path_probe",
            "parse_ok": int(parsed is not None and not record.get("error")),
            "pred_code_paths": len(code_preds),
            "pred_api_paths": len(api_preds),
            "invented_code_paths": sum(1 for p in code_preds if p not in code_allowed),
            "invented_api_paths": sum(1 for p in api_preds if p not in api_allowed),
            "invented_code_path_rate": (sum(1 for p in code_preds if p not in code_allowed) / len(code_preds)) if code_preds else 0.0,
            "invented_api_path_rate": (sum(1 for p in api_preds if p not in api_allowed) / len(api_preds)) if api_preds else 0.0,
        })
    return rows


def mean(values):
    values = [float(v) for v in values]
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values, iterations=5000, seed=13):
    values = [float(v) for v in values]
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    estimates = []
    n = len(values)
    for _ in range(iterations):
        estimates.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    estimates.sort()
    return estimates[int(0.025 * iterations)], estimates[int(0.975 * iterations)]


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


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["condition"])].append(row)
    out = []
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
    for (model, condition), items in sorted(groups.items()):
        summary = {"model": model, "condition": condition, "n": len(items)}
        for metric in metrics:
            vals = [float(item[metric]) for item in items]
            low, high = bootstrap_ci(vals)
            summary[metric] = round(mean(vals), 4)
            summary[f"{metric}_ci_low"] = round(low, 4)
            summary[f"{metric}_ci_high"] = round(high, 4)
        out.append(summary)
    return out


def paired_deltas(rows: list[dict]) -> list[dict]:
    by_key = {(r["model"], r["condition"], r["task_id"]): r for r in rows}
    contrasts = [
        ("baseline_to_evidence_bounded", "qwen2.5-coder:14b", "baseline", "evidence_bounded"),
        ("no_api_to_evidence_bounded", "qwen2.5-coder:14b", "no_api_evidence", "evidence_bounded"),
        ("scope_rules_to_evidence_bounded", "qwen2.5-coder:14b", "scope_rules", "evidence_bounded"),
    ]
    out = []
    for name, model, left, right in contrasts:
        task_ids = sorted({r["task_id"] for r in rows if r["model"] == model and r["condition"] in {left, right}})
        for metric in ["unsupported_any", "unsupported_name", "unsupported_workflow_step_rate", "name_token_f1"]:
            diffs = []
            for task_id in task_ids:
                a = by_key.get((model, left, task_id))
                b = by_key.get((model, right, task_id))
                if a and b:
                    diffs.append(float(b[metric]) - float(a[metric]))
            low, high = bootstrap_ci(diffs)
            out.append({
                "contrast": name,
                "model": model,
                "metric": metric,
                "n": len(diffs),
                "right_minus_left_mean": round(mean(diffs), 4),
                "ci_low": round(low, 4),
                "ci_high": round(high, 4),
                "right_better": sum(1 for d in diffs if d < 0) if metric.startswith("unsupported") else sum(1 for d in diffs if d > 0),
                "tie": sum(1 for d in diffs if abs(d) < 1e-12),
                "left_better": sum(1 for d in diffs if d > 0) if metric.startswith("unsupported") else sum(1 for d in diffs if d < 0),
            })
    return out


def taxonomy_counts(rows: list[dict], path_rows: list[dict]) -> list[dict]:
    counts = Counter()
    for row in rows:
        if row["condition"] != "evidence_bounded":
            continue
        if int(row["unsupported_actor"]):
            counts["Invented or unsupported actor"] += 1
        if int(row["unsupported_name"]):
            counts["Unsupported feature or use-case name"] += 1
        if int(row["unsupported_description"]):
            counts["Unsupported behavioral description"] += 1
        if float(row["unsupported_workflow_step_rate"]) >= 0.5:
            counts["Unsupported workflow steps"] += 1
    for row in path_rows:
        if row["invented_code_paths"]:
            counts["Invented code path"] += row["invented_code_paths"]
        if row["invented_api_paths"]:
            counts["Invented API path"] += row["invented_api_paths"]
    return [{"category": key, "count": value} for key, value in counts.most_common()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(PROJECT / "results"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    gold = load_gold()
    rows = []
    for model, condition, path in RUN_CONFIGS:
        if not path.exists():
            continue
        for record in read_jsonl(path):
            task_id = record.get("task_id", "")
            if task_id in gold:
                rows.append(evaluate_prediction(record, model, condition, gold[task_id]))
    path_rows = evaluate_paths(gold)
    summaries = summarize(rows)
    deltas = paired_deltas(rows)
    taxonomy = taxonomy_counts(rows, path_rows)
    write_csv(out_dir / "hallucination_metrics.csv", rows)
    write_csv(out_dir / "hallucination_summary.csv", summaries)
    write_csv(out_dir / "paired_prompt_deltas.csv", deltas)
    write_csv(out_dir / "path_hallucination_metrics.csv", path_rows)
    write_csv(out_dir / "hallucination_taxonomy_counts.csv", taxonomy)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "tasks": len(gold),
            "prediction_rows": len(rows),
            "path_probe_rows": len(path_rows),
            "models": sorted({r["model"] for r in rows}),
            "conditions": sorted({r["condition"] for r in rows}),
        }, handle, indent=2)
    print(f"wrote {len(rows)} hallucination rows and {len(path_rows)} path rows to {out_dir}")


if __name__ == "__main__":
    main()
