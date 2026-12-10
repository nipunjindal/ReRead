"""Rollout diagnostics that are not about text: action following and generic scene retention.

These separate "the model forgot the text" from "the model didn't turn back" and "the model forgot everything".
"""

from dataclasses import dataclass

import cv2
import numpy as np

from reread.geometry import Intrinsics


@dataclass(frozen=True)
class YawTrack:
    commanded: np.ndarray  # (T,) cumulative commanded yaw, degrees, per video frame
    estimated: np.ndarray  # (T,) cumulative estimated yaw from horizontal image shift

    def error_at(self, frame: int) -> float:
        return float(self.estimated[frame] - self.commanded[frame])

    @property
    def final_error(self) -> float:
        return float(self.estimated[-1] - self.commanded[-1])

    @property
    def peak_ratio(self) -> float:
        """Estimated / commanded peak |yaw|; 1.0 = turned as far as asked."""
        peak = np.max(np.abs(self.commanded))
        return float(np.max(np.abs(self.estimated)) / peak) if peak > 1e-6 else float("nan")


@dataclass(frozen=True)
class ContentShift:
    """Cumulative image-content shift from phase correlation between consecutive frames.

    shift: (T, 2) cumulative (dx, dy) in full-resolution pixels; row 0 is (0, 0). Unreliable steps contribute 0.
    reliable: (T,) bool; False where the step from the previous frame had a weak correlation peak.
    """

    shift: np.ndarray
    reliable: np.ndarray


def content_shift(video: np.ndarray, scale: int = 2, min_response: float = 0.1) -> ContentShift:
    """Estimate per-frame content shift. Video: (T, H, W, 3) uint8."""
    win = None
    steps = [(0.0, 0.0)]
    ok = [True]
    prev = None
    for frame in video:
        g = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (g.shape[1] // scale, g.shape[0] // scale)).astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is not None:
            (dx, dy), response = cv2.phaseCorrelate(prev, g, win)
            good = response >= min_response
            steps.append((dx * scale, dy * scale) if good else (0.0, 0.0))
            ok.append(good)
        prev = g
    return ContentShift(np.cumsum(np.asarray(steps), 0), np.asarray(ok))


def estimate_yaw(cs: ContentShift, intr: Intrinsics) -> np.ndarray:
    """Cumulative yaw (deg) from `content_shift` output. Content moves left (dx < 0) when the camera turns right."""
    step_dx = np.diff(cs.shift[:, 0], prepend=0.0)
    return -np.cumsum(np.degrees(np.arctan(step_dx / intr.focal)))


def commanded_yaw(mouse: list[list[float]], deg_per_unit: float) -> np.ndarray:
    return np.cumsum([0.0] + [m[1] * deg_per_unit for m in mouse[1:]])


def scene_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalised cross-correlation of downsampled grayscale frames, in [-1, 1]."""
    ga, gb = (cv2.resize(cv2.cvtColor(np.asarray(x), cv2.COLOR_RGB2GRAY), (160, 88)).astype(np.float64) for x in (a, b))
    ga, gb = ga - ga.mean(), gb - gb.mean()
    return float((ga * gb).sum() / (np.sqrt((ga**2).sum() * (gb**2).sum()) + 1e-9))
