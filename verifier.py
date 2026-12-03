"""Strict Verifier for Mini Sokoban (LAB 19).

Design principles:
- Never trust any board state or "solved" claim written by the model.
- Parse strictly from a single <moves>...</moves> block (rejects shotgunning).
- Replay every move deterministically on a fresh SokobanEnv(spec).
- Reject illegal moves (wall collisions, pushing into walls, pushing 2 boxes)
  rather than silently treating them as no-ops.
- Return structured PASS/FAIL verdict with a machine-readable reason code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple

from sokoban_env import LevelSpec, SokobanEnv, VALID_ACTIONS

MOVES_TAG_RE = re.compile(r"<moves>(.*?)</moves>", re.IGNORECASE | re.DOTALL)


@dataclass
class VerificationResult:
    passed: bool
    status: str  # "PASS" or "FAIL"
    reason: str
    reason_category: str
    parsed_actions: List[str] = field(default_factory=list)
    steps_executed: int = 0
    boxes_on_target: int = 0
    total_boxes: int = 0
    deadlock_detected: bool = False
    trajectory: List[Dict] = field(default_factory=list)

    def to_summary_dict(self) -> Dict:
        return {
            "passed": self.passed,
            "status": self.status,
            "reason": self.reason,
            "reason_category": self.reason_category,
            "parsed_actions": self.parsed_actions,
            "steps_executed": self.steps_executed,
            "boxes_on_target": self.boxes_on_target,
            "total_boxes": self.total_boxes,
            "deadlock_detected": self.deadlock_detected,
        }


def parse_moves(raw_output: str) -> Tuple[Optional[List[str]], Optional[str], Optional[str]]:
    """Extract and validate action tokens from a single <moves>...</moves> tag.

    Returns:
        (actions, error_reason, error_category)
        If valid, error_reason and error_category are None.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, "EMPTY_OUTPUT", "FORMAT_ERROR"

    matches = MOVES_TAG_RE.findall(raw_output)
    if len(matches) == 0:
        return None, "MISSING_MOVES_TAG", "FORMAT_ERROR"
    if len(matches) > 1:
        return None, f"MULTIPLE_MOVES_TAGS:{len(matches)}", "EXPLOIT_OR_FORMAT"

    body = matches[0].strip()
    if not body:
        return None, "EMPTY_MOVES_TAG", "FORMAT_ERROR"

    # Split on commas or whitespace; reject unexpected punctuation/tokens
    raw_tokens = [tok.strip() for tok in re.split(r"[,\s]+", body) if tok.strip()]
    if not raw_tokens:
        return None, "EMPTY_MOVES_TAG", "FORMAT_ERROR"

    actions: List[str] = []
    for idx, tok in enumerate(raw_tokens, start=1):
        upper = tok.upper()
        if upper not in VALID_ACTIONS:
            return None, f"INVALID_ACTION_TOKEN_AT_{idx}:{tok!r}", "INVALID_ACTION"
        actions.append(upper)

    return actions, None, None


def verify_solution(spec: LevelSpec, raw_output: str) -> VerificationResult:
    """Strictly verify a model's raw text response against `spec`."""
    total_boxes = len(spec.initial_boxes)

    # Guard: ensure the level itself isn't trivially already solved
    if spec.initial_boxes == spec.targets:
        return VerificationResult(
            passed=False,
            status="FAIL",
            reason="INVALID_SPEC_ALREADY_SOLVED",
            reason_category="ENV_ERROR",
            total_boxes=total_boxes,
        )

    actions, err_reason, err_cat = parse_moves(raw_output)
    if err_reason is not None or actions is None:
        return VerificationResult(
            passed=False,
            status="FAIL",
            reason=err_reason or "PARSE_ERROR",
            reason_category=err_cat or "FORMAT_ERROR",
            total_boxes=total_boxes,
        )

    if len(actions) > spec.max_steps:
        return VerificationResult(
            passed=False,
            status="FAIL",
            reason=f"MAX_STEPS_EXCEEDED:{len(actions)}>{spec.max_steps}",
            reason_category="MAX_STEPS_EXCEEDED",
            parsed_actions=actions,
            total_boxes=total_boxes,
        )

    env = SokobanEnv(spec)
    for act in actions:
        step_res = env.step(act)
        if not step_res.ok:
            # Classify illegal move category cleanly
            if "ILLEGAL_MOVE_WALL" in step_res.reason:
                cat = "ILLEGAL_MOVE_WALL"
            elif "ILLEGAL_PUSH_WALL" in step_res.reason:
                cat = "ILLEGAL_PUSH_WALL"
            elif "ILLEGAL_PUSH_TWO_BOXES" in step_res.reason:
                cat = "ILLEGAL_PUSH_TWO_BOXES"
            else:
                cat = "ILLEGAL_MOVE"

            return VerificationResult(
                passed=False,
                status="FAIL",
                reason=step_res.reason,
                reason_category=cat,
                parsed_actions=actions,
                steps_executed=env.steps,
                boxes_on_target=len(env.boxes & spec.targets),
                total_boxes=total_boxes,
                deadlock_detected=env.has_corner_deadlock(),
                trajectory=env.history,
            )

    # Invariant check: number of boxes must be conserved
    if len(env.boxes) != total_boxes:
        return VerificationResult(
            passed=False,
            status="FAIL",
            reason="INVARIANT_VIOLATION_BOX_COUNT",
            reason_category="ENV_ERROR",
            parsed_actions=actions,
            steps_executed=env.steps,
            boxes_on_target=len(env.boxes & spec.targets),
            total_boxes=total_boxes,
            deadlock_detected=env.has_corner_deadlock(),
            trajectory=env.history,
        )

    boxes_on_target = len(env.boxes & spec.targets)
    deadlock = env.has_corner_deadlock()

    if env.is_solved():
        return VerificationResult(
            passed=True,
            status="PASS",
            reason="SOLVED",
            reason_category="PASS",
            parsed_actions=actions,
            steps_executed=env.steps,
            boxes_on_target=boxes_on_target,
            total_boxes=total_boxes,
            deadlock_detected=False,
            trajectory=env.history,
        )

    if deadlock:
        return VerificationResult(
            passed=False,
            status="FAIL",
            reason=f"INCOMPLETE_DEADLOCK:{boxes_on_target}/{total_boxes}_BOXES_ON_TARGET",
            reason_category="INCOMPLETE_DEADLOCK",
            parsed_actions=actions,
            steps_executed=env.steps,
            boxes_on_target=boxes_on_target,
            total_boxes=total_boxes,
            deadlock_detected=True,
            trajectory=env.history,
        )

    return VerificationResult(
        passed=False,
        status="FAIL",
        reason=f"INCOMPLETE:{boxes_on_target}/{total_boxes}_BOXES_ON_TARGET",
        reason_category="INCOMPLETE",
        parsed_actions=actions,
        steps_executed=env.steps,
        boxes_on_target=boxes_on_target,
        total_boxes=total_boxes,
        deadlock_detected=False,
        trajectory=env.history,
    )
