"""Generate, verify, and filter a synthetic Mini Sokoban dataset via OpenRouter (LAB 19).

Usage examples:
    # Pilot run (10 tasks x 2 rollouts = 20 runs) to measure pass rate p
    python generate_dataset.py --difficulty easy --num-tasks 10 --rollouts 2 --out-dir data_pilot

    # Full run (25 tasks x 4 rollouts = 100 runs)
    python generate_dataset.py --difficulty mixed --num-tasks 25 --rollouts 4 --out-dir data
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from sokoban_env import LevelSpec, build_prompt, generate_level
from verifier import verify_solution

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SYSTEM_PROMPT = (
    "You are an expert puzzle solver. Solve the Mini Sokoban board carefully by "
    "tracking the player and box coordinates step by step. Output your final sequence "
    "of moves inside a single <moves>...</moves> tag using comma-separated actions "
    "from {U, D, L, R}."
)


def build_task_list(
    num_tasks: int,
    difficulty: str,
    start_seed: int,
) -> List[LevelSpec]:
    specs: List[LevelSpec] = []
    for i in range(num_tasks):
        seed = start_seed + i
        if difficulty == "mixed":
            # 50% easy, 50% medium for a well-balanced difficulty distribution
            diff = "easy" if i % 2 == 0 else "medium"
        else:
            diff = difficulty
        specs.append(generate_level(seed=seed, difficulty=diff))
    return specs


def run_single_rollout(
    client: OpenAI,
    model: str,
    spec: LevelSpec,
    rollout_idx: int,
    temperature: float,
    max_tokens: int,
    max_retries: int = 3,
) -> Dict:
    prompt = build_prompt(spec)
    task_id = f"{spec.difficulty}_seed{spec.seed}"
    t0 = time.perf_counter()
    raw_response = ""
    finish_reason = None
    api_error = None
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw_response = resp.choices[0].message.content or ""
            finish_reason = resp.choices[0].finish_reason
            if resp.usage is not None:
                usage = {
                    "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(resp.usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(resp.usage, "total_tokens", 0) or 0,
                }
            api_error = None
            break
        except Exception as exc:
            api_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(2.0 * attempt)

    latency = round(time.perf_counter() - t0, 3)

    if api_error is not None:
        verdict_dict = {
            "passed": False,
            "status": "FAIL",
            "reason": f"API_ERROR:{api_error}",
            "reason_category": "API_ERROR",
            "parsed_actions": [],
            "steps_executed": 0,
            "boxes_on_target": 0,
            "total_boxes": len(spec.initial_boxes),
            "deadlock_detected": False,
        }
        trajectory: List[Dict] = []
    else:
        verdict = verify_solution(spec, raw_response)
        verdict_dict = verdict.to_summary_dict()
        trajectory = verdict.trajectory

    return {
        "task_id": task_id,
        "seed": spec.seed,
        "difficulty": spec.difficulty,
        "rollout_idx": rollout_idx,
        "model": model,
        "temperature": temperature,
        "level_spec": spec.to_dict(),
        "prompt": prompt,
        "raw_response": raw_response,
        "finish_reason": finish_reason,
        "verdict": verdict_dict,
        "trajectory": trajectory,
        "usage": usage,
        "latency_sec": latency,
        "api_error": api_error,
    }


def write_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def filter_and_export(records: List[Dict], out_dir: Path) -> None:
    # Sort deterministically by (seed, difficulty, rollout_idx)
    records.sort(key=lambda r: (r["seed"], r["difficulty"], r["rollout_idx"]))

    # 1. Raw rollouts (full audit trail for reproducible stats)
    write_jsonl(out_dir / "raw_rollouts.jsonl", records)

    # 2. Kept dataset (PASS only, formatted for SFT / trajectory training)
    kept: List[Dict] = []
    for r in records:
        if r["verdict"]["passed"]:
            kept.append(
                {
                    "task_id": r["task_id"],
                    "seed": r["seed"],
                    "difficulty": r["difficulty"],
                    "rollout_idx": r["rollout_idx"],
                    "model": r["model"],
                    "prompt": r["prompt"],
                    "response": r["raw_response"],
                    "actions": r["verdict"]["parsed_actions"],
                    "steps_executed": r["verdict"]["steps_executed"],
                    "optimal_steps": r["level_spec"]["optimal_steps"],
                    "trajectory": r["trajectory"],
                }
            )
    write_jsonl(out_dir / "dataset_kept.jsonl", kept)

    # 3. Rejected samples (diverse sample across every failure category)
    by_cat: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        if not r["verdict"]["passed"]:
            by_cat[r["verdict"]["reason_category"]].append(r)

    rejected_samples: List[Dict] = []
    for cat in sorted(by_cat.keys()):
        for r in by_cat[cat][:4]:
            rejected_samples.append(
                {
                    "task_id": r["task_id"],
                    "seed": r["seed"],
                    "difficulty": r["difficulty"],
                    "rollout_idx": r["rollout_idx"],
                    "reason": r["verdict"]["reason"],
                    "reason_category": r["verdict"]["reason_category"],
                    "parsed_actions": r["verdict"]["parsed_actions"],
                    "steps_executed": r["verdict"]["steps_executed"],
                    "boxes_on_target": r["verdict"]["boxes_on_target"],
                    "total_boxes": r["verdict"]["total_boxes"],
                    "raw_response_excerpt": r["raw_response"][:600],
                }
            )
    write_jsonl(out_dir / "dataset_rejected_samples.jsonl", rejected_samples)

    # 4. DPO preference pairs (tasks with BOTH pass and fail)
    by_task: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_task[r["task_id"]].append(r)

    dpo_pairs: List[Dict] = []
    for task_id, group in sorted(by_task.items()):
        passes = [r for r in group if r["verdict"]["passed"]]
        fails = [r for r in group if not r["verdict"]["passed"] and not r["api_error"]]
        if passes and fails:
            # Pick shortest passing solution as chosen, and first fail as rejected
            best_pass = min(passes, key=lambda r: r["verdict"]["steps_executed"])
            rep_fail = fails[0]
            dpo_pairs.append(
                {
                    "task_id": task_id,
                    "seed": best_pass["seed"],
                    "difficulty": best_pass["difficulty"],
                    "prompt": best_pass["prompt"],
                    "chosen": best_pass["raw_response"],
                    "chosen_steps": best_pass["verdict"]["steps_executed"],
                    "rejected": rep_fail["raw_response"],
                    "rejected_reason": rep_fail["verdict"]["reason"],
                }
            )
    write_jsonl(out_dir / "dpo_pairs.jsonl", dpo_pairs)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Generate synthetic Sokoban dataset via OpenRouter")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("OPENROUTER_MODEL", "anthropic/claude-haiku-4.5"),
        help="OpenRouter model ID (default: env OPENROUTER_MODEL)",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        choices=["easy", "medium", "hard", "expert", "mixed"],
        default="expert",
        help="Task difficulty tier",
    )
    parser.add_argument("--num-tasks", type=int, default=20, help="Number of distinct seeds")
    parser.add_argument("--rollouts", type=int, default=4, help="Rollouts k per task")
    parser.add_argument("--start-seed", type=int, default=1, help="Starting seed")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=3500, help="Max completion tokens")
    parser.add_argument("--workers", type=int, default=4, help="Parallel API workers")
    parser.add_argument("--out-dir", type=str, default="data", help="Output directory")
    args = parser.parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit(
            "ERROR: OPENROUTER_API_KEY is not set. Create a .env file from .env.example."
        )

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/synthetic-dataset-lab19",
            "X-Title": "LAB19-MiniSokoban-SyntheticDataset",
        },
    )

    print(
        f"Generating {args.num_tasks} Sokoban levels (difficulty={args.difficulty}, "
        f"start_seed={args.start_seed}) with exact BFS..."
    )
    specs = build_task_list(args.num_tasks, args.difficulty, args.start_seed)
    total_jobs = len(specs) * args.rollouts
    print(
        f"Running {total_jobs} rollouts ({len(specs)} tasks x {args.rollouts} rollouts) "
        f"on model={args.model}, temp={args.temperature}, workers={args.workers}..."
    )

    jobs: List[Tuple[LevelSpec, int]] = [
        (spec, r_idx) for spec in specs for r_idx in range(1, args.rollouts + 1)
    ]

    records: List[Dict] = []
    pass_count = 0
    done_count = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(
                run_single_rollout,
                client,
                args.model,
                spec,
                r_idx,
                args.temperature,
                args.max_tokens,
            ): (spec, r_idx)
            for spec, r_idx in jobs
        }
        for fut in as_completed(future_map):
            rec = fut.result()
            records.append(rec)
            done_count += 1
            if rec["verdict"]["passed"]:
                pass_count += 1
            status = rec["verdict"]["status"]
            reason = rec["verdict"]["reason"]
            print(
                f"[{done_count:>3}/{total_jobs}] {rec['task_id']} r{rec['rollout_idx']} -> "
                f"{status:<4} ({reason}) [{rec['latency_sec']}s]"
            )

    out_dir = Path(args.out_dir)
    filter_and_export(records, out_dir)
    print(
        f"\nDone! {pass_count}/{total_jobs} PASS ({100.0 * pass_count / max(1, total_jobs):.1f}%). "
        f"Saved outputs to {out_dir.resolve()}."
    )


if __name__ == "__main__":
    main()
