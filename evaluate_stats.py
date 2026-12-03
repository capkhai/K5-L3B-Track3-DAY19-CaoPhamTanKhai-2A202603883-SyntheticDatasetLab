"""Reproducible verification and statistics calculator for LAB 19.

Re-runs `verifier.verify_solution` from scratch on every record in
`data/raw_rollouts.jsonl`, checks 100% agreement with stored verdicts,
and prints exact dataset counts and failure breakdowns.

Usage:
    python evaluate_stats.py --input data/raw_rollouts.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Dict, List

from sokoban_env import LevelSpec
from verifier import verify_solution


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-verify raw rollouts and print exact stats")
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw_rollouts.jsonl",
        help="Path to raw_rollouts.jsonl",
    )
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        raise SystemExit(f"ERROR: File not found: {path}")

    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise SystemExit("ERROR: Input file is empty.")

    mismatches = 0
    total_pass = 0
    total_fail = 0
    cat_counts: Counter = Counter()
    by_task: Dict[str, List[bool]] = defaultdict(list)
    by_diff: Dict[str, List[bool]] = defaultdict(list)
    pass_steps: List[int] = []
    pass_opt_steps: List[int] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    models = set()

    for rec in records:
        models.add(rec.get("model", "unknown"))
        usage = rec.get("usage", {})
        total_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)

        if rec.get("api_error"):
            passed = False
            cat = "API_ERROR"
        else:
            spec = LevelSpec.from_dict(rec["level_spec"])
            fresh = verify_solution(spec, rec["raw_response"])
            stored = rec["verdict"]
            if fresh.passed != stored["passed"] or fresh.reason != stored["reason"]:
                mismatches += 1
            passed = fresh.passed
            cat = fresh.reason_category
            if passed:
                pass_steps.append(fresh.steps_executed)
                pass_opt_steps.append(spec.optimal_steps)

        if passed:
            total_pass += 1
        else:
            total_fail += 1
            cat_counts[cat] += 1

        by_task[rec["task_id"]].append(passed)
        by_diff[rec["difficulty"]].append(passed)

    total_rollouts = len(records)
    num_tasks = len(by_task)
    tasks_any_pass = sum(1 for arr in by_task.values() if any(arr))
    tasks_both = sum(1 for arr in by_task.values() if any(arr) and not all(arr))
    tasks_all_pass = sum(1 for arr in by_task.values() if all(arr))
    tasks_all_fail = sum(1 for arr in by_task.values() if not any(arr))

    print("=" * 72)
    print(f"REPRODUCIBLE DATASET STATS ({path})")
    print("=" * 72)
    print(f"Models               : {', '.join(sorted(models))}")
    print(f"Re-verify mismatches : {mismatches} / {total_rollouts} (must be 0)")
    print(f"Total tasks          : {num_tasks}")
    print(f"Total rollouts       : {total_rollouts}")
    print(f"PASS (kept)          : {total_pass} ({100.0 * total_pass / total_rollouts:.1f}%)")
    print(f"FAIL (rejected)      : {total_fail} ({100.0 * total_fail / total_rollouts:.1f}%)")
    print("-" * 72)
    print(f"Tasks with >=1 PASS (SFT)      : {tasks_any_pass}/{num_tasks} ({100.0 * tasks_any_pass / num_tasks:.1f}%)")
    print(f"Tasks with PASS & FAIL (DPO/RL): {tasks_both}/{num_tasks} ({100.0 * tasks_both / num_tasks:.1f}%)")
    print(f"Tasks ALL PASS                 : {tasks_all_pass}/{num_tasks}")
    print(f"Tasks ALL FAIL                 : {tasks_all_fail}/{num_tasks}")
    print("-" * 72)
    print("Pass rate by difficulty:")
    for diff in sorted(by_diff.keys()):
        arr = by_diff[diff]
        p = sum(arr)
        print(f"  - {diff:<8}: {p}/{len(arr)} ({100.0 * p / len(arr):.1f}%)")

    if pass_steps:
        avg_steps = sum(pass_steps) / len(pass_steps)
        avg_opt = sum(pass_opt_steps) / len(pass_opt_steps)
        print("-" * 72)
        print(f"Avg steps on PASS    : {avg_steps:.2f} (avg BFS optimal: {avg_opt:.2f})")

    print("-" * 72)
    print("Failure reason breakdown:")
    if not cat_counts:
        print("  (none)")
    else:
        for cat, cnt in cat_counts.most_common():
            print(f"  - {cat:<26}: {cnt} ({100.0 * cnt / max(1, total_fail):.1f}% of fails)")

    print("-" * 72)
    print(
        f"Total tokens         : {total_prompt_tokens + total_completion_tokens:,} "
        f"(prompt: {total_prompt_tokens:,}, completion: {total_completion_tokens:,})"
    )
    print("=" * 72)

    assert mismatches == 0, f"Found {mismatches} re-verification mismatches!"


if __name__ == "__main__":
    main()
