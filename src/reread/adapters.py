"""Map pose-space trajectories to model-native controls.

Each trajectory step becomes `frames_per_step` video frames. Evaluation frame k*frames_per_step corresponds to
`traj.poses[k]`, so rollout and reference render stay aligned.
"""

from dataclasses import dataclass

import numpy as np

from reread.trajectory import Trajectory


@dataclass(frozen=True)
class MatrixGame2Adapter:
    """Matrix-Game 2.0 universal: keyboard [W, S, A, D] multi-hot, mouse [pitch, yaw] per video frame.

    `deg_per_mouse_unit` was calibrated by phase correlation on a constant camera_r rollout (0.1 -> ~1.08 deg/frame
    at our 70 deg HFOV).
    """

    frames_per_step: int = 4
    deg_per_mouse_unit: float = 10.8
    block: int = 3  # latent frames per generation block
    name: str = "matrix-game-2"
    speed: float | None = 0.12  # calibrated median forward speed, world units per step (MG2 is not metric)

    def controls(self, traj: Trajectory) -> tuple[list[list[float]], list[list[float]], int]:
        """Returns (keyboard rows, mouse rows, number of trajectory poses covered)."""
        keys = {"none": [0, 0, 0, 0], "forward": [1, 0, 0, 0], "back": [0, 1, 0, 0], "left": [0, 0, 1, 0]}
        keys["right"] = [0, 0, 0, 1]
        kb: list[list[float]] = [[0.0] * 4]
        ms: list[list[float]] = [[0.0, 0.0]]
        for s in traj.steps:
            per_frame_yaw = s.action.yaw / self.frames_per_step / self.deg_per_mouse_unit
            per_frame_pitch = s.action.pitch / self.frames_per_step / self.deg_per_mouse_unit
            for _ in range(self.frames_per_step):
                kb.append([float(v) for v in keys[s.action.move]])
                ms.append([per_frame_pitch, per_frame_yaw])
        n_lat = (len(kb) - 1) // 4 + 1
        target = -(-n_lat // self.block) * self.block
        pad = 4 * (target - 1) + 1 - len(kb)
        kb += [[0.0] * 4] * pad
        ms += [[0.0, 0.0]] * pad
        return kb, ms, len(traj.poses)

    def commanded_yaw(self, traj: Trajectory) -> np.ndarray:
        """Cumulative commanded yaw per video frame (degrees), shape (n_frames,)."""
        _, ms, _ = self.controls(traj)
        return np.cumsum([0.0] + [m[1] * self.deg_per_mouse_unit for m in ms[1:]])


@dataclass(frozen=True)
class PoseAdapter:
    """Models conditioned on explicit camera poses (e.g. SANA-WM): poses are linearly interpolated per frame."""

    name: str
    frames_per_step: int = 4
    speed: float | None = None  # metric models use the trajectory's own default speed

    def frame_poses(self, traj: Trajectory) -> list[list[float]]:
        """Per-video-frame [x, y, z, yaw_deg, pitch_deg]; frame k*frames_per_step equals traj.poses[k]."""
        ps = np.array([[p.x, p.y, p.z, p.yaw, p.pitch] for p in traj.poses])
        t = np.arange((len(ps) - 1) * self.frames_per_step + 1) / self.frames_per_step
        return np.stack([np.interp(t, np.arange(len(ps)), ps[:, j]) for j in range(5)], 1).tolist()

    def commanded_yaw(self, traj: Trajectory) -> np.ndarray:
        return np.array([p[3] - traj.start.yaw for p in self.frame_poses(traj)])


Adapter = MatrixGame2Adapter | PoseAdapter


def get_adapter(model: str) -> Adapter:
    match model:
        case "matrix-game-2":
            return MatrixGame2Adapter()
        case "sana-wm":
            return PoseAdapter("sana-wm")
        case "oracle":
            return MatrixGame2Adapter(name="oracle")
        case _:
            # Any other model: 4 frames per step, metric poses. Its runner reads whichever controls it needs.
            return PoseAdapter(model)
