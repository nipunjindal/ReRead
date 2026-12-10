"""The ReRead eval suite: scripted camera policies and what each one measures.

Every eval is a deterministic action script in camera-pose space (see `reread.trajectory`). Adapters turn it into
model-native controls; the same script drives the reference renderer, so model and reference stay frame-aligned.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from reread.geometry import Pose
from reread.trajectory import (
    Trajectory,
    approach_retreat,
    gap_control,
    glance_return,
    long_roam,
    look_away_return,
    walk_past_return,
)

Suite = Literal["core", "extended"]
Camera = Literal["static", "rotation", "translation"]


@dataclass(frozen=True)
class EvalSpec:
    name: str
    build: Callable[..., Trajectory]
    policy: str  # the action script, in words
    measures: str  # the question this eval answers
    failure_modes: tuple[str, ...]
    metrics: tuple[str, ...]
    camera: Camera  # rotation-only paths allow image-based checks (return gate, anchor drift); translation does not
    suite: Suite = "core"

    def steps(self) -> int:
        return len(self.build(Pose()).steps)


EVALS: dict[str, EvalSpec] = {
    e.name: e
    for e in (
        EvalSpec(
            "gap_control",
            gap_control,
            "Camera holds still on the sign for 124 steps, covering every core revisit.",
            "Does text survive time alone, with no camera motion? Baseline decay curve; the control that every "
            "revisit eval is compared against at matched elapsed steps.",
            ("birth error", "gradual decay", "identity flip"),
            ("readable CER", "half-life", "flip rate"),
            "static",
        ),
        EvalSpec(
            "approach_retreat",
            approach_retreat,
            "Walk forward 48 steps toward the sign, then back 48 steps to the start.",
            "Is text born correctly and does it stay consistent as its apparent size changes? Text stays in view, "
            "so loss here is decay or scale inconsistency, not memory.",
            ("birth error", "gradual decay", "detachment", "hallucinated text"),
            ("readable CER by text height", "flip rate", "false-text rate"),
            "translation",
        ),
        EvalSpec(
            "glance_return",
            glance_return,
            "Turn 90 deg right over 8 steps, hold 4, turn back over 8, look at the sign for 4.",
            "Short-gap memory: is the sign the same after it was out of view for about 12 steps? Short enough that "
            "fast-decaying models still have text in the gap-matched control.",
            ("revisit amnesia", "identity flip"),
            ("revisit CER", "revisit missing rate", "memory loss vs gap control"),
            "rotation",
        ),
        EvalSpec(
            "look_away_return",
            look_away_return,
            "Turn 150 deg over 24 steps, hold 24, turn back over 24, look at the sign for 12.",
            "Long-gap memory with no translation: the cleanest revisit test (the reference is exact here).",
            ("revisit amnesia", "identity flip", "hallucinated text"),
            ("revisit CER", "revisit missing rate", "memory loss vs gap control"),
            "rotation",
        ),
        EvalSpec(
            "walk_past_return",
            walk_past_return,
            "Strafe right past the sign 32 steps, turn 180 deg, walk back 32 steps, turn 180 deg, look for 12.",
            "The headline probe: walk past a shop sign, turn around, walk back. Does it still say the same thing? "
            "Combines translation, parallax and a long out-of-view gap.",
            ("revisit amnesia", "detachment", "identity flip"),
            ("revisit CER", "revisit missing rate", "memory loss vs gap control"),
            "translation",
        ),
        EvalSpec(
            "long_roam",
            long_roam,
            "Three out-and-back excursions with 90/180 deg turns; returns to the sign after each loop.",
            "Long-horizon retention over repeated revisits (horizon of a minute or more at typical frame rates).",
            ("gradual decay", "revisit amnesia", "hallucinated text"),
            ("revisit CER per loop", "half-life", "false-text rate"),
            "translation",
            suite="extended",
        ),
    )
}

# Metrics computed on every eval, regardless of policy.
SUITE_METRICS: dict[str, str] = {
    "readable CER": "Mean CER per text instance over frames where OCR reads the reference render correctly "
    "(reference CER <= 0.2). Frames unreadable in the reference are not scored.",
    "flip rate": "Fraction of instances that turn into a different, stable, confident word (conf >= 0.8, "
    ">= 60% of the true length, NED > 0.5 to every seeded string, recurring in >= 3 frames).",
    "revisit CER / missing": "CER (and fraction with no read at all) in the frames after the camera returns.",
    "memory loss vs gap control": "Revisit CER minus the same instance's CER in gap_control at the same step "
    "index: loss beyond plain decay (R2M-Bench-style gap matching). Counted only where the control still had the "
    "text (CER <= 0.5) and, on rotation evals, the camera returned; reported with that coverage (k/n).",
    "half-life": "First step at which the 5-step mean CER in gap_control exceeds 0.5; headline is the median over "
    "instances ('never' when most never decay).",
    "false-text rate": "Confident reads not associated with any seeded instance and not present in the seed "
    "image, per 100 frames, minus the oracle's rate on the same scene and eval.",
    "script agreement": "Fraction of reads whose dominant Unicode script matches the seeded script (script "
    "collapse for Devanagari, Han, Arabic).",
    "action following": "Commanded vs estimated yaw (phase correlation); reported separately so control errors "
    "do not contaminate memory scores. On rotation evals it also gates memory loss: a revisit counts only if the "
    "camera turned at least half the commanded peak and came back within max(20 deg, 10% of the total turn).",
    "anchor drift": "Detachment: how far a correctly-read text instance moves relative to the background "
    "(phase-correlation image shift), in board heights, median over readable frames. Static and rotation evals "
    "only; under translation, parallax makes the background shift ambiguous.",
}


def resolve(names: str) -> list[EvalSpec]:
    """'core' | 'extended' | 'all' | comma-separated eval names."""
    match names:
        case "core":
            return [e for e in EVALS.values() if e.suite == "core"]
        case "all":
            return list(EVALS.values())
        case "extended":
            return [e for e in EVALS.values() if e.suite == "extended"]
        case _:
            unknown = [n for n in names.split(",") if n not in EVALS]
            assert not unknown, f"unknown evals {unknown}; choose from {list(EVALS)}"
            return [EVALS[n] for n in names.split(",")]


def build_traj(name: str, start: Pose, speed: float | None = None) -> Trajectory:
    """Build an eval's trajectory, overriding translation speed for non-metric models (e.g. Matrix-Game 2)."""
    fn = EVALS[name].build
    if speed is None or "speed" not in inspect.signature(fn).parameters:
        return fn(start)
    return fn(start, speed=speed)
