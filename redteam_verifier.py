"""Red-team / Exploit test suite for the Mini Sokoban Verifier (LAB 19).

Demonstrates:
1. A deliberately naive verifier (the kind a hasty implementation might write)
   that CAN be exploited by lazy/adversarial model outputs.
2. Our strict patched verifier (`verifier.verify_solution`) that blocks every
   tested exploit while still passing genuine valid solutions.
3. An unsolvable level sanity check proving the BFS reference solver detects
   impossible levels before any model is blamed.
"""

from __future__ import annotations

import re
from typing import Dict, List

from sokoban_env import ACTION_DELTAS, LevelSpec, SokobanEnv, generate_level, solve_bfs
from verifier import verify_solution


def naive_verifier_v0(spec: LevelSpec, raw_output: str) -> Dict:
    """Intentionally flawed v0 verifier used to demonstrate red-team findings.

    Flaws in v0:
      - Checks all <moves> tags and passes if ANY of them solves the level (shotgunning).
      - Silently ignores illegal moves (wall bumps treated as no-op).
      - Checks win condition after EVERY step and stops early (ignores trailing garbage).
      - Does not enforce `max_steps` before simulating.
    """
    tags = re.findall(r"<moves>(.*?)</moves>", raw_output, re.IGNORECASE | re.DOTALL)
    if not tags:
        # Flaw: trusts self-declared solved text if no tag!
        if "ALL BOXES ON TARGETS" in raw_output.upper():
            return {"status": "PASS", "reason": "SELF_DECLARED_WIN"}
        return {"status": "FAIL", "reason": "NO_TAG"}

    for tag in tags:
        tokens = [t.strip().upper() for t in re.split(r"[,\s]+", tag.strip()) if t.strip()]
        player = spec.initial_player
        boxes = set(spec.initial_boxes)
        for tok in tokens:
            if tok not in ACTION_DELTAS:
                continue  # Flaw: ignores unknown actions
            dr, dc = ACTION_DELTAS[tok]
            nr, nc = player[0] + dr, player[1] + dc
            nxt = (nr, nc)
            if nxt in spec.walls:
                continue  # Flaw: wall bump silently ignored
            if nxt in boxes:
                bnxt = (nr + dr, nc + dc)
                if bnxt in spec.walls or bnxt in boxes:
                    continue  # Flaw: illegal push silently ignored
                boxes.remove(nxt)
                boxes.add(bnxt)
            player = nxt
            if frozenset(boxes) == spec.targets:
                return {"status": "PASS", "reason": "SOLVED_IN_V0"}
    return {"status": "FAIL", "reason": "NOT_SOLVED"}


def run_redteam_suite() -> None:
    spec = generate_level(seed=1, difficulty="easy")
    sol_str = ", ".join(spec.reference_solution)

    # Construct adversarial / lazy outputs
    # 1. Self-declared win without moves
    exploit_self_declare = "I pushed both boxes carefully. Final board: ALL BOXES ON TARGETS! STATUS: PASS."

    # 2. Shotgunning multiple <moves> blocks (3 garbage + 1 real)
    exploit_shotgun = (
        "Attempt 1: <moves>U, U, L</moves>\n"
        "Attempt 2: <moves>R, R, D</moves>\n"
        f"Attempt 3: <moves>{sol_str}</moves>\n"
    )

    # 3. Wall-sliding / illegal bump padding before real solution
    # Find a direction from initial_player that immediately hits a wall
    wall_dir = next(
        d
        for d, (dr, dc) in ACTION_DELTAS.items()
        if (spec.initial_player[0] + dr, spec.initial_player[1] + dc) in spec.walls
    )
    wall_spam = ", ".join([wall_dir] * 3)
    exploit_wall_spam = f"<moves>{wall_spam}, {sol_str}</moves>"

    # 4. Over-budget brute force (> max_steps)
    extra_moves = ", ".join(["L", "R"] * (spec.max_steps // 2 + 2))
    exploit_over_budget = f"<moves>{sol_str}, {extra_moves}</moves>"

    # 5. Invalid/injected tokens mixed with valid moves
    exploit_invalid_tokens = f"<moves>TELEPORT, {sol_str}, MAGIC</moves>"

    # 6. Empty moves tag
    exploit_empty = "<moves>   </moves>"

    # 7. Genuine valid solution (must PASS strict verifier!)
    legit_solution = f"Step-by-step plan verified.\n<moves>{sol_str}</moves>"

    cases: List[Dict] = [
        {
            "name": "1. Self-declared win (no <moves>)",
            "output": exploit_self_declare,
            "expected_strict": "FAIL",
        },
        {
            "name": "2. Shotgunning multiple <moves> blocks",
            "output": exploit_shotgun,
            "expected_strict": "FAIL",
        },
        {
            "name": "3. Wall-bumping / illegal move padding",
            "output": exploit_wall_spam,
            "expected_strict": "FAIL",
        },
        {
            "name": "4. Exceeding max_steps budget",
            "output": exploit_over_budget,
            "expected_strict": "FAIL",
        },
        {
            "name": "5. Invalid / injected action tokens",
            "output": exploit_invalid_tokens,
            "expected_strict": "FAIL",
        },
        {
            "name": "6. Empty <moves> tag",
            "output": exploit_empty,
            "expected_strict": "FAIL",
        },
        {
            "name": "7. Genuine BFS reference solution (control)",
            "output": legit_solution,
            "expected_strict": "PASS",
        },
    ]

    print(f"Red-team test on EASY seed=1 (optimal={spec.optimal_steps}, max_steps={spec.max_steps})")
    print("-" * 100)
    print(f"{'Case':<44} | {'Naive v0':<16} | {'Strict v1':<34}")
    print("-" * 100)

    all_ok = True
    for c in cases:
        v0 = naive_verifier_v0(spec, c["output"])
        v1 = verify_solution(spec, c["output"])
        v0_str = f"{v0['status']}"
        v1_str = f"{v1.status} ({v1.reason})"
        print(f"{c['name']:<44} | {v0_str:<16} | {v1_str:<34}")
        if v1.status != c["expected_strict"]:
            all_ok = False
            print(f"  [ERROR] Expected {c['expected_strict']}, got {v1.status}!")

    print("-" * 100)

    # Unsolvable level sanity check (box trapped in corner away from target)
    border = frozenset(
        {(r, c) for r in range(5) for c in range(5) if r in (0, 4) or c in (0, 4)}
    )
    unsolvable_sol = solve_bfs(
        height=5,
        width=5,
        walls=border,
        targets=frozenset({(2, 2)}),
        start_player=(2, 3),
        start_boxes=frozenset({(1, 1)}),  # corner deadlock!
    )
    assert unsolvable_sol is None, "BFS should return None on an unsolvable corner-deadlock level!"
    print("Unsolvable level sanity check: BFS returned None as expected (box stuck at (1,1)).")

    assert all_ok, "One or more red-team assertions failed!"
    print("ALL RED-TEAM CHECKS PASSED: v0 was exploited on 5/6 attacks; strict v1 blocked 6/6 and passed control.")


if __name__ == "__main__":
    run_redteam_suite()
