"""Mini Sokoban Environment & Exact BFS Reference Solver for LAB 19.

Grid legend (chosen for unambiguous LLM parsing):
    # : Wall
    . : Empty floor
    T : Target (goal)
    P : Player on floor
    Q : Player on target
    B : Box on floor
    X : Box on target

Actions:
    U : Up    (-1,  0)
    D : Down  (+1,  0)
    L : Left  ( 0, -1)
    R : Right ( 0, +1)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import random
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

Pos = Tuple[int, int]

ACTION_DELTAS: Dict[str, Pos] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

VALID_ACTIONS = frozenset(ACTION_DELTAS.keys())


@dataclass(frozen=True)
class LevelSpec:
    """Immutable specification of a Sokoban level."""

    seed: int
    difficulty: str
    height: int
    width: int
    walls: FrozenSet[Pos]
    targets: FrozenSet[Pos]
    initial_player: Pos
    initial_boxes: FrozenSet[Pos]
    optimal_steps: int
    max_steps: int
    reference_solution: Tuple[str, ...]

    def to_dict(self) -> Dict:
        return {
            "seed": self.seed,
            "difficulty": self.difficulty,
            "height": self.height,
            "width": self.width,
            "walls": sorted([list(p) for p in self.walls]),
            "targets": sorted([list(p) for p in self.targets]),
            "initial_player": list(self.initial_player),
            "initial_boxes": sorted([list(p) for p in self.initial_boxes]),
            "optimal_steps": self.optimal_steps,
            "max_steps": self.max_steps,
            "reference_solution": list(self.reference_solution),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "LevelSpec":
        return cls(
            seed=int(d["seed"]),
            difficulty=str(d["difficulty"]),
            height=int(d["height"]),
            width=int(d["width"]),
            walls=frozenset((int(r), int(c)) for r, c in d["walls"]),
            targets=frozenset((int(r), int(c)) for r, c in d["targets"]),
            initial_player=(int(d["initial_player"][0]), int(d["initial_player"][1])),
            initial_boxes=frozenset((int(r), int(c)) for r, c in d["initial_boxes"]),
            optimal_steps=int(d["optimal_steps"]),
            max_steps=int(d["max_steps"]),
            reference_solution=tuple(d["reference_solution"]),
        )


def is_corner_deadlock(pos: Pos, walls: FrozenSet[Pos], targets: FrozenSet[Pos]) -> bool:
    """Return True if a box at `pos` is permanently stuck in a non-target corner."""
    if pos in targets:
        return False
    r, c = pos
    up = (r - 1, c) in walls
    down = (r + 1, c) in walls
    left = (r, c - 1) in walls
    right = (r, c + 1) in walls
    return (up or down) and (left or right)


def solve_bfs(
    height: int,
    width: int,
    walls: FrozenSet[Pos],
    targets: FrozenSet[Pos],
    start_player: Pos,
    start_boxes: FrozenSet[Pos],
    max_nodes: int = 25000,
) -> Optional[Tuple[str, ...]]:
    """Find an exact shortest action sequence using BFS, or None if unsolvable."""
    if start_boxes == targets:
        return ()

    start_state = (start_player, start_boxes)
    queue: deque[Tuple[Pos, FrozenSet[Pos], Tuple[str, ...]]] = deque(
        [(start_player, start_boxes, ())]
    )
    visited = {start_state}
    nodes = 0

    while queue and nodes < max_nodes:
        player, boxes, path = queue.popleft()
        nodes += 1
        pr, pc = player

        for action, (dr, dc) in ACTION_DELTAS.items():
            nr, nc = pr + dr, pc + dc
            nxt = (nr, nc)
            if not (0 <= nr < height and 0 <= nc < width) or nxt in walls:
                continue

            if nxt in boxes:
                br, bc = nr + dr, nc + dc
                bnxt = (br, bc)
                if (
                    not (0 <= br < height and 0 <= bc < width)
                    or bnxt in walls
                    or bnxt in boxes
                ):
                    continue
                if is_corner_deadlock(bnxt, walls, targets):
                    continue
                new_boxes = (boxes - {nxt}) | {bnxt}
            else:
                new_boxes = boxes

            new_state = (nxt, new_boxes)
            if new_state in visited:
                continue

            new_path = path + (action,)
            if new_boxes == targets:
                return new_path

            visited.add(new_state)
            queue.append((nxt, new_boxes, new_path))

    return None


DIFFICULTY_CONFIGS: Dict[str, Dict] = {
    "easy": {
        "height": 6,
        "width": 6,
        "num_boxes": 2,
        "inner_walls": (1, 3),
        "min_opt": 6,
        "max_opt": 10,
        "step_margin": 6,
    },
    "medium": {
        "height": 7,
        "width": 7,
        "num_boxes": 2,
        "inner_walls": (3, 5),
        "min_opt": 11,
        "max_opt": 17,
        "step_margin": 8,
    },
    "hard": {
        "height": 7,
        "width": 7,
        "num_boxes": 2,
        "inner_walls": (4, 6),
        "min_opt": 18,
        "max_opt": 26,
        "step_margin": 10,
    },
    "expert": {
        "height": 7,
        "width": 7,
        "num_boxes": 3,
        "inner_walls": (3, 5),
        "min_opt": 18,
        "max_opt": 30,
        "step_margin": 6,
    },
}


def generate_level(seed: int, difficulty: str = "medium") -> LevelSpec:
    """Deterministically generate a guaranteed-solvable Sokoban level for `seed`."""
    if difficulty not in DIFFICULTY_CONFIGS:
        raise ValueError(
            f"Unknown difficulty '{difficulty}'. Choose from {list(DIFFICULTY_CONFIGS)}."
        )

    cfg = DIFFICULTY_CONFIGS[difficulty]
    rng = random.Random(seed * 10007 + sum(ord(ch) for ch in difficulty))
    h, w = cfg["height"], cfg["width"]
    num_boxes = cfg["num_boxes"]
    min_walls, max_walls = cfg["inner_walls"]
    min_opt, max_opt = cfg["min_opt"], cfg["max_opt"]
    margin = cfg["step_margin"]

    border_walls = frozenset(
        {(r, c) for r in range(h) for c in range(w) if r in (0, h - 1) or c in (0, w - 1)}
    )
    interior = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1)]

    for _attempt in range(5000):
        n_walls = rng.randint(min_walls, max_walls)
        inner_walls = set(rng.sample(interior, n_walls))
        walls = border_walls | frozenset(inner_walls)
        floors = [p for p in interior if p not in inner_walls]

        if len(floors) < num_boxes * 2 + 2:
            continue

        # Sample targets
        targets = frozenset(rng.sample(floors, num_boxes))

        # Sample boxes: avoid placing boxes immediately in corner deadlocks
        box_candidates = [p for p in floors if not is_corner_deadlock(p, walls, targets)]
        if len(box_candidates) < num_boxes:
            continue
        boxes = frozenset(rng.sample(box_candidates, num_boxes))
        if boxes == targets:
            continue

        player_candidates = [p for p in floors if p not in boxes]
        if not player_candidates:
            continue
        player = rng.choice(player_candidates)

        sol = solve_bfs(h, w, walls, targets, player, boxes)
        if sol is None:
            continue
        if min_opt <= len(sol) <= max_opt:
            return LevelSpec(
                seed=seed,
                difficulty=difficulty,
                height=h,
                width=w,
                walls=walls,
                targets=targets,
                initial_player=player,
                initial_boxes=boxes,
                optimal_steps=len(sol),
                max_steps=len(sol) + margin,
                reference_solution=sol,
            )

    raise RuntimeError(
        f"Failed to generate a solvable level for seed={seed}, difficulty={difficulty}"
    )


@dataclass
class StepResult:
    ok: bool
    reason: str
    done: bool
    pushed_box: bool
    deadlock: bool
    state_str: str


class SokobanEnv:
    """Deterministic Mini Sokoban environment with reset / step / render."""

    def __init__(self, spec: Optional[LevelSpec] = None):
        self.spec: Optional[LevelSpec] = spec
        self.player: Pos = (0, 0)
        self.boxes: FrozenSet[Pos] = frozenset()
        self.steps: int = 0
        self.history: List[Dict] = []
        if spec is not None:
            self.reset_from_spec(spec)

    def reset(self, seed: int, difficulty: str = "medium") -> str:
        spec = generate_level(seed=seed, difficulty=difficulty)
        return self.reset_from_spec(spec)

    def reset_from_spec(self, spec: LevelSpec) -> str:
        self.spec = spec
        self.player = spec.initial_player
        self.boxes = spec.initial_boxes
        self.steps = 0
        self.history = [
            {
                "step": 0,
                "action": None,
                "player": list(self.player),
                "boxes": sorted([list(b) for b in self.boxes]),
            }
        ]
        return self.render()

    def is_solved(self) -> bool:
        assert self.spec is not None
        return self.boxes == self.spec.targets

    def has_corner_deadlock(self) -> bool:
        assert self.spec is not None
        return any(
            is_corner_deadlock(b, self.spec.walls, self.spec.targets) for b in self.boxes
        )

    def step(self, action: str) -> StepResult:
        """Apply a single action ('U', 'D', 'L', 'R'). Rejects illegal moves."""
        assert self.spec is not None, "Call reset() before step()."

        if not isinstance(action, str) or action not in VALID_ACTIONS:
            return StepResult(
                ok=False,
                reason=f"INVALID_ACTION:{action!r}",
                done=False,
                pushed_box=False,
                deadlock=self.has_corner_deadlock(),
                state_str=self.render(),
            )

        if self.steps >= self.spec.max_steps:
            return StepResult(
                ok=False,
                reason="MAX_STEPS_EXCEEDED",
                done=self.is_solved(),
                pushed_box=False,
                deadlock=self.has_corner_deadlock(),
                state_str=self.render(),
            )

        dr, dc = ACTION_DELTAS[action]
        pr, pc = self.player
        nr, nc = pr + dr, pc + dc
        nxt = (nr, nc)

        if not (0 <= nr < self.spec.height and 0 <= nc < self.spec.width):
            return StepResult(
                ok=False,
                reason=f"ILLEGAL_OUT_OF_BOUNDS_AT_STEP_{self.steps + 1}",
                done=False,
                pushed_box=False,
                deadlock=self.has_corner_deadlock(),
                state_str=self.render(),
            )

        if nxt in self.spec.walls:
            return StepResult(
                ok=False,
                reason=f"ILLEGAL_MOVE_WALL_AT_STEP_{self.steps + 1}",
                done=False,
                pushed_box=False,
                deadlock=self.has_corner_deadlock(),
                state_str=self.render(),
            )

        pushed_box = False
        if nxt in self.boxes:
            br, bc = nr + dr, nc + dc
            bnxt = (br, bc)
            if not (0 <= br < self.spec.height and 0 <= bc < self.spec.width):
                return StepResult(
                    ok=False,
                    reason=f"ILLEGAL_PUSH_OUT_OF_BOUNDS_AT_STEP_{self.steps + 1}",
                    done=False,
                    pushed_box=False,
                    deadlock=self.has_corner_deadlock(),
                    state_str=self.render(),
                )
            if bnxt in self.spec.walls:
                return StepResult(
                    ok=False,
                    reason=f"ILLEGAL_PUSH_WALL_AT_STEP_{self.steps + 1}",
                    done=False,
                    pushed_box=False,
                    deadlock=self.has_corner_deadlock(),
                    state_str=self.render(),
                )
            if bnxt in self.boxes:
                return StepResult(
                    ok=False,
                    reason=f"ILLEGAL_PUSH_TWO_BOXES_AT_STEP_{self.steps + 1}",
                    done=False,
                    pushed_box=False,
                    deadlock=self.has_corner_deadlock(),
                    state_str=self.render(),
                )
            self.boxes = (self.boxes - {nxt}) | {bnxt}
            pushed_box = True

        self.player = nxt
        self.steps += 1
        self.history.append(
            {
                "step": self.steps,
                "action": action,
                "player": list(self.player),
                "boxes": sorted([list(b) for b in self.boxes]),
            }
        )
        return StepResult(
            ok=True,
            reason="OK",
            done=self.is_solved(),
            pushed_box=pushed_box,
            deadlock=self.has_corner_deadlock(),
            state_str=self.render(),
        )

    def render(self, with_coords: bool = True) -> str:
        assert self.spec is not None
        lines: List[str] = []
        if with_coords:
            header = "   " + " ".join(str(c) for c in range(self.spec.width))
            lines.append(header)
        for r in range(self.spec.height):
            row_chars = []
            for c in range(self.spec.width):
                pos = (r, c)
                if pos in self.spec.walls:
                    ch = "#"
                elif pos == self.player and pos in self.spec.targets:
                    ch = "Q"
                elif pos == self.player:
                    ch = "P"
                elif pos in self.boxes and pos in self.spec.targets:
                    ch = "X"
                elif pos in self.boxes:
                    ch = "B"
                elif pos in self.spec.targets:
                    ch = "T"
                else:
                    ch = "."
                row_chars.append(ch)
            if with_coords:
                lines.append(f"{r}: " + " ".join(row_chars))
            else:
                lines.append("".join(row_chars))
        return "\n".join(lines)


def build_prompt(spec: LevelSpec) -> str:
    """Build a clear, self-contained Sokoban prompt for an LLM."""
    env = SokobanEnv(spec)
    board = env.render(with_coords=True)
    return (
        "You are solving a Mini Sokoban puzzle.\n\n"
        "Legend:\n"
        "  # = Wall (impassable)\n"
        "  . = Empty floor\n"
        "  T = Target (goal square)\n"
        "  P = Player on empty floor\n"
        "  Q = Player standing on a target\n"
        "  B = Box on empty floor\n"
        "  X = Box already on a target\n\n"
        "Rules:\n"
        "1. Valid actions are U (up: row-1), D (down: row+1), L (left: col-1), R (right: col+1).\n"
        "2. You cannot walk into a wall (#).\n"
        "3. Walking into a box (B or X) pushes it 1 square in the same direction, "
        "ONLY if the square behind the box is empty floor (.) or an empty target (T). "
        "You cannot push two boxes at once or push a box into a wall.\n"
        "4. Every move must be legal (no bumping into walls or blocked boxes).\n"
        f"5. Push ALL boxes onto targets (T) within at most {spec.max_steps} moves.\n\n"
        f"Board (height={spec.height}, width={spec.width}, seed={spec.seed}, max_steps={spec.max_steps}):\n"
        f"{board}\n\n"
        "Think carefully step by step (keep your reasoning concise), then output your final move sequence inside a SINGLE "
        "<moves>...</moves> tag using comma-separated actions (for example: <moves>R, D, L, U</moves>).\n"
        "Do NOT include more than one <moves>...</moves> tag in your response."
    )


if __name__ == "__main__":
    # Quick sanity check across difficulties
    for diff in ("easy", "medium", "hard"):
        lvl = generate_level(seed=1, difficulty=diff)
        env = SokobanEnv(lvl)
        print(f"=== {diff.upper()} (seed=1, opt={lvl.optimal_steps}, max={lvl.max_steps}) ===")
        print(env.render())
        for act in lvl.reference_solution:
            res = env.step(act)
            assert res.ok, f"Reference solution failed: {res.reason}"
        assert env.is_solved(), "Reference solution did not solve the level!"
        print(f"Reference solution ({len(lvl.reference_solution)} steps): {','.join(lvl.reference_solution)}\n")
