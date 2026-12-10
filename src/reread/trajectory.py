"""Trajectories defined in camera-pose space plus the per-step action stream that produces them.

Each step is one action; adapters map steps to a model's native controls (WASD + mouse, camera poses, ...).
Segments are labelled so metrics can locate approach / look-away / revisit windows.
"""

from dataclasses import dataclass, replace
from typing import Literal

from reread.geometry import Pose

Move = Literal["none", "forward", "back", "left", "right"]
Phase = Literal["seed", "approach", "retreat", "pass", "look_away", "away", "return", "revisit", "roam"]


@dataclass(frozen=True)
class Action:
    move: Move = "none"
    yaw: float = 0.0  # degrees this step, + = turn right
    pitch: float = 0.0


@dataclass(frozen=True)
class Step:
    action: Action
    pose: Pose  # pose AFTER applying the action
    phase: Phase


@dataclass(frozen=True)
class Trajectory:
    name: str
    start: Pose
    steps: tuple[Step, ...]
    speed: float  # world units per move step

    @property
    def poses(self) -> list[Pose]:
        return [self.start] + [s.pose for s in self.steps]

    @property
    def phases(self) -> list[Phase]:
        return ["seed"] + [s.phase for s in self.steps]


def apply(pose: Pose, a: Action, speed: float) -> Pose:
    yaw = pose.yaw + a.yaw
    p = Pose(pose.x, pose.y, pose.z, yaw, pose.pitch + a.pitch)
    match a.move:
        case "forward":
            d = p.forward() * speed
        case "back":
            d = -p.forward() * speed
        case "right":
            d = p.right() * speed
        case "left":
            d = -p.right() * speed
        case "none":
            d = p.forward() * 0.0
    return Pose(p.x + d[0], p.y + d[1], p.z + d[2], p.yaw, p.pitch)


class _Builder:
    def __init__(self, name: str, start: Pose, speed: float) -> None:
        self.name, self.start, self.speed = name, start, speed
        self.pose = start
        self.steps: list[Step] = []

    def add(self, n: int, phase: Phase, move: Move = "none", yaw: float = 0.0) -> "_Builder":
        for _ in range(n):
            a = Action(move, yaw)
            self.pose = apply(self.pose, a, self.speed)
            self.steps.append(Step(a, self.pose, phase))
        return self

    def turn(self, degrees: float, n: int, phase: Phase, move: Move = "none") -> "_Builder":
        return self.add(n, phase, move, degrees / n)

    def build(self) -> Trajectory:
        return Trajectory(self.name, self.start, tuple(self.steps), self.speed)


def approach_retreat(start: Pose, n: int = 48, speed: float = 0.08) -> Trajectory:
    """Walk toward the text, then back away to the start position (tests birth + apparent-size scaling)."""
    return _Builder("approach_retreat", start, speed).add(n, "approach", "forward").add(n, "retreat", "back").build()


def look_away_return(start: Pose, turn_deg: float = 150.0, n_turn: int = 24, n_hold: int = 24) -> Trajectory:
    """Rotate in place away from the text, hold, rotate back. Pure revisit test with no translation."""
    b = _Builder("look_away_return", start, 0.0)
    return (
        b.turn(turn_deg, n_turn, "look_away")
        .add(n_hold, "away")
        .turn(-turn_deg, n_turn, "return")
        .add(n_turn // 2, "revisit")
        .build()
    )


def glance_return(start: Pose, turn_deg: float = 90.0, n_turn: int = 8, n_hold: int = 4) -> Trajectory:
    """Short look-away (~20 steps to revisit), so memory is probed before fast-decaying models lose text anyway."""
    return replace(look_away_return(start, turn_deg, n_turn, n_hold), name="glance_return")


def walk_past_return(start: Pose, n_pass: int = 32, speed: float = 0.08, n_turn: int = 24) -> Trajectory:
    """The headline probe: walk past the sign, turn around, walk back to the start, turn to face it again.

    After the 180-degree turn, strafing right moves back along the original path.
    """
    b = _Builder("walk_past_return", start, speed)
    b.add(n_pass, "pass", "right").turn(180.0, n_turn, "look_away").add(n_pass, "away", "right")
    return b.turn(180.0, n_turn, "return").add(n_turn // 2, "revisit").build()


def gap_control(start: Pose, n: int = 124) -> Trajectory:
    """Non-revisit control: stare at the text through the last revisit of every core eval."""
    return _Builder("gap_control", start, 0.0).add(n, "revisit").build()


def long_roam(start: Pose, loops: int = 3, speed: float = 0.08) -> Trajectory:
    """Repeated out-and-back excursions with turns; long-horizon decay and repeated revisits."""
    b = _Builder("long_roam", start, speed)
    for _ in range(loops):
        b.add(16, "roam", "forward").turn(90.0, 12, "look_away").add(16, "away", "forward")
        b.turn(180.0, 24, "away").add(16, "away", "forward").turn(-90.0, 12, "return")
        b.add(16, "roam", "back").add(8, "revisit")
    return b.build()


TRAJECTORIES = {
    "approach_retreat": approach_retreat,
    "look_away_return": look_away_return,
    "glance_return": glance_return,
    "walk_past_return": walk_past_return,
    "gap_control": gap_control,
    "long_roam": long_roam,
}
