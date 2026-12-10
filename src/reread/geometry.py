"""Pinhole camera geometry in OpenCV convention (x right, y down, z forward)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    hfov_deg: float = 70.0

    @property
    def focal(self) -> float:
        return 0.5 * self.width / np.tan(np.deg2rad(self.hfov_deg) / 2)

    @property
    def K(self) -> np.ndarray:
        f = self.focal
        return np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1]], dtype=np.float64)


@dataclass(frozen=True)
class Pose:
    """Camera pose: position in world units, yaw (positive = turn right) and pitch (positive = look up) in degrees."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def rotation(self) -> np.ndarray:
        """World-to-camera rotation matrix, shape (3, 3)."""
        yaw, pitch = np.deg2rad(self.yaw), np.deg2rad(self.pitch)
        # camera-to-world: yaw about +y, then pitch about camera x (look up = negative y in OpenCV)
        ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        rx = np.array([[1, 0, 0], [0, np.cos(pitch), np.sin(pitch)], [0, -np.sin(pitch), np.cos(pitch)]])
        return (ry @ rx).T

    def forward(self) -> np.ndarray:
        """Unit forward vector on the ground plane, shape (3,)."""
        yaw = np.deg2rad(self.yaw)
        return np.array([np.sin(yaw), 0.0, np.cos(yaw)])

    def right(self) -> np.ndarray:
        yaw = np.deg2rad(self.yaw)
        return np.array([np.cos(yaw), 0.0, -np.sin(yaw)])


def project(points: np.ndarray, pose: Pose, intr: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Project world points.

    Args:
        points: (N, 3) world coordinates.
        pose: camera pose.
        intr: camera intrinsics.

    Returns:
        (pixels (N, 2), depth (N,)). Pixels are meaningless where depth <= 0.
    """
    assert points.ndim == 2 and points.shape[1] == 3
    cam = (pose.rotation() @ (points - pose.position).T).T
    depth = cam[:, 2]
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    pix = (intr.K @ (cam / safe[:, None]).T).T[:, :2]
    return pix, depth


def unproject(pixels: np.ndarray, depth: np.ndarray, pose: Pose, intr: Intrinsics) -> np.ndarray:
    """Inverse of `project` for pixels (N, 2) at z-depth (N,). Returns world points (N, 3)."""
    homo = np.concatenate([pixels, np.ones((len(pixels), 1))], axis=1)
    cam = (np.linalg.inv(intr.K) @ homo.T).T * depth[:, None]
    return (pose.rotation().T @ cam.T).T + pose.position
