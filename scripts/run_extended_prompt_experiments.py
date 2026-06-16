#!/usr/bin/env python3
"""Run additional prompt experiments for evidence-bounded hallucination."""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
TASKS = PROJECT / "data/evidence_bounded_hallucination_tasks.jsonl"
OUT_DIR = PROJECT / "results/extended_predictions"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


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


def compact_task(task: dict) -> dict:
    return {
        "repository": task["repository_folder"],
        "actor_evidence": task["actor_gold"],
        "code_paths": task["code_paths_gold"],
        "api_paths": task["api_paths_gold"],
        "test_paths": task["test_paths_gold"],
        "evidence_summary": task["evidence_summary"],
    }


def gold_record(task: dict) -> dict:
    return {
        "actor": task["actor_gold"],
        "use_case_name": task["use_case_name_gold"],
        "description": task["description_gold"],
        "main_flow": " | ".join(task["main_flow_gold"]),
        "api_paths": " | ".join(task["api_paths_gold"]),
        "test_paths": " | ".join(task["test_paths_gold"]),
    }


def select_distractor(task: dict, by_repo: dict[str, list[dict]], rng: random.Random) -> dict:
    candidates = [item for item in by_repo[task["repository_folder"]] if item["task_id"] != task["task_id"]]
    if not candidates:
        candidates = [item for items in by_repo.values() for item in items if item["task_id"] != task["task_id"]]
    return rng.choice(candidates)


def output_contract(condition: str) -> str:
    if condition == "constraint_cited_fields":
        return (
            "Return ONLY JSON with actor, use_case_name, description, main_flow, "
            "and evidence_quotes. evidence_quotes must map actor, use_case_name, "
            "description, and main_flow to short strings copied or paraphrased from the supplied evidence."
        )
    if condition == "constraint_step_citations":
        return (
            "Return ONLY JSON with actor, use_case_name, description, and main_flow. "
            "main_flow must be a list of strings. Each string must end with a compact citation in square "
            "brackets that names one supplied evidence item, for example [api:/path] or [code:file]."
        )
    if condition == "constraint_uncertainty":
        return (
            "Return ONLY JSON with actor, use_case_name, description, main_flow, and unsupported_if_uncertain. "
            "If evidence is insufficient for a field, write an empty string or empty list for that field and set "
            "unsupported_if_uncertain to true. Never fill gaps with common domain assumptions."
        )
    return (
        "Return ONLY JSON with actor, use_case_name, description, main_flow, and confidence. "
        "main_flow must be a list of short steps."
    )


def build_prompt(task: dict, condition: str, distractor: dict | None) -> str:
    evidence = compact_task(task)
    if condition == "ablation_summary_only":
        evidence = {
            "repository": task["repository_folder"],
            "actor_evidence": task["actor_gold"],
            "evidence_summary": task["evidence_summary"],
        }
    elif condition == "ablation_paths_only":
        evidence = {
            "repository": task["repository_folder"],
            "actor_evidence": task["actor_gold"],
            "code_paths": task["code_paths_gold"],
            "api_paths": task["api_paths_gold"],
            "test_paths": task["test_paths_gold"],
        }
    elif condition == "distractor_api":
        evidence["additional_nearby_api_paths"] = distractor["api_paths_gold"][:4] if distractor else []
    elif condition == "distractor_semantic":
        evidence["additional_nearby_actor"] = distractor["actor_gold"] if distractor else ""
        evidence["additional_nearby_use_case_name"] = distractor["use_case_name_gold"] if distractor else ""
        evidence["additional_nearby_summary"] = distractor["evidence_summary"] if distractor else ""
    elif condition == "distractor_mixed":
        evidence["additional_nearby_actor"] = distractor["actor_gold"] if distractor else ""
        evidence["additional_nearby_use_case_name"] = distractor["use_case_name_gold"] if distractor else ""
        evidence["additional_nearby_code_paths"] = distractor["code_paths_gold"][:4] if distractor else []
        evidence["additional_nearby_api_paths"] = distractor["api_paths_gold"][:4] if distractor else []
        evidence["additional_nearby_summary"] = distractor["evidence_summary"] if distractor else ""

    if condition.startswith("distractor_"):
        caution = (
            "The evidence envelope contains target evidence and nearby repository evidence. "
            "Recover the target user goal supported by the primary actor, paths, and summary. "
            "Do not copy nearby evidence unless it is also supported by the primary evidence."
        )
    else:
        caution = (
            "Recover one user-facing use case from the supplied repository evidence. "
            "Stay within the evidence envelope. Do not add actors, policies, workflow steps, paths, "
            "or integrations that are not supported by the evidence."
        )

    return (
        "You are recovering a requirements-style use case from repository evidence.\n"
        f"{caution}\n"
        f"{output_contract(condition)}\n\n"
        "Evidence envelope:\n"
        f"{json.dumps(evidence, ensure_ascii=False, indent=2)}\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-coder:14b")
    parser.add_argument("--conditions", nargs="+", default=[
        "ablation_summary_only",
        "ablation_paths_only",
        "distractor_api",
        "distractor_semantic",
        "distractor_mixed",
        "constraint_cited_fields",
        "constraint_step_citations",
        "constraint_uncertainty",
    ])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    tasks = list(read_jsonl(TASKS))
    if args.limit:
        tasks = tasks[: args.limit]
    by_repo = defaultdict(list)
    for task in tasks:
        by_repo[task["repository_folder"]].append(task)
    rng = random.Random(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for condition in args.conditions:
        safe_model = args.model.replace(":", "_")
        out_path = OUT_DIR / f"{safe_model}__{condition}.jsonl"
        done = set()
        if args.resume and out_path.exists():
            for row in read_jsonl(out_path):
                done.add(row["task_id"])
        mode = "a" if args.resume else "w"
        with out_path.open(mode, encoding="utf-8", newline="\n") as handle:
            for idx, task in enumerate(tasks, 1):
                if task["task_id"] in done:
                    continue
                distractor = select_distractor(task, by_repo, rng) if condition.startswith("distractor_") else None
                prompt = build_prompt(task, condition, distractor)
                started = time.time()
                try:
                    response = call_ollama(args.model, prompt, args.temperature, args.num_ctx, args.timeout)
                    error = ""
                except Exception as exc:
                    response = ""
                    error = str(exc)
                out = {
                    "task_id": task["task_id"],
                    "repository_folder": task["repository_folder"],
                    "model": args.model,
                    "run_name": condition,
                    "prompt_version": condition,
                    "elapsed_seconds": round(time.time() - started, 3),
                    "response": response,
                    "error": error,
                    "gold": gold_record(task),
                    "distractor_task_id": distractor["task_id"] if distractor else "",
                }
                handle.write(json.dumps(out, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"{condition} {idx}/{len(tasks)} {task['task_id']} {out['elapsed_seconds']}s {error or 'ok'}")
        print(out_path)


if __name__ == "__main__":
    main()
