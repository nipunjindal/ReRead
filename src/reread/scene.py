"""Seed scenes: planar text carriers placed in 3D, rendered as textures.

Each `TextInstance` is a rectangular board in world space. The same geometry drives both the seed image
(frame 0 composited onto a background photo) and the reference renderer used to decide which frames are
legibly scoreable.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reread.geometry import Intrinsics, Pose, project, unproject

Script = Literal["latin", "devanagari", "han", "arabic"]

FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
FONTS: dict[Script, tuple[str, ...]] = {
    "latin": ("NotoSans-Bold.ttf", "NotoSerif-Bold.ttf", "Oswald.ttf", "NotoSansMono-Bold.ttf"),
    "devanagari": ("NotoSansDevanagari-Bold.ttf",),
    "han": ("NotoSansSC-Bold.otf",),
    "arabic": ("NotoSansArabic-Bold.ttf",),
}


@dataclass(frozen=True)
class TextInstance:
    """A text carrier.

    Attributes:
        id: unique id within the scene.
        text: ground-truth string.
        script: writing system.
        font: font file name under FONT_DIR.
        corners: world-space quad (4, 3) as nested lists, order TL, TR, BR, BL.
        board_rgb / text_rgb: colours.
        misspelled: True when `text` is a deliberate non-word (catches lexical autocorrection).
    """

    id: str
    text: str
    script: Script
    font: str
    corners: tuple[tuple[float, float, float], ...]
    board_rgb: tuple[int, int, int] = (250, 245, 230)
    text_rgb: tuple[int, int, int] = (20, 20, 20)
    misspelled: bool = False

    @property
    def corners_np(self) -> np.ndarray:
        return np.asarray(self.corners, dtype=np.float64)

    @property
    def size(self) -> tuple[float, float]:
        c = self.corners_np
        return float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[3] - c[0]))


@dataclass(frozen=True)
class Scene:
    id: str
    intrinsics: Intrinsics
    start: Pose
    instances: tuple[TextInstance, ...]
    background: str | None = None
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @staticmethod
    def from_json(s: str) -> "Scene":
        d = json.loads(s)

        def inst(i: dict[str, Any]) -> TextInstance:
            fixed: dict[str, Any] = {
                **i,
                "corners": tuple(tuple(c) for c in i["corners"]),
                "board_rgb": tuple(i["board_rgb"]),
                "text_rgb": tuple(i["text_rgb"]),
            }
            return TextInstance(**fixed)

        insts = tuple(inst(i) for i in d["instances"])
        return Scene(
            id=d["id"],
            intrinsics=Intrinsics(**d["intrinsics"]),
            start=Pose(**d["start"]),
            instances=insts,
            background=d.get("background"),
            meta=d.get("meta", {}),
        )


TEXTURE_PX_PER_UNIT = 256


def render_texture(inst: TextInstance) -> np.ndarray:
    """Render the board texture. Returns RGB uint8 (H, W, 3) with aspect matching the world quad."""
    w_u, h_u = inst.size
    W, H = max(32, int(w_u * TEXTURE_PX_PER_UNIT)), max(16, int(h_u * TEXTURE_PX_PER_UNIT))
    img = Image.new("RGB", (W, H), inst.board_rgb)
    draw = ImageDraw.Draw(img)
    border = max(2, H // 20)
    draw.rectangle([border, border, W - border - 1, H - border - 1], outline=inst.text_rgb, width=border)
    font_path = str(FONT_DIR / inst.font)
    lo, hi = 4, H
    while hi - lo > 1:  # largest font size that fits with margins
        mid = (lo + hi) // 2
        bbox = draw.textbbox((0, 0), inst.text, font=ImageFont.truetype(font_path, mid))
        fits = (bbox[2] - bbox[0]) <= 0.86 * W and (bbox[3] - bbox[1]) <= 0.66 * H
        lo, hi = (mid, hi) if fits else (lo, mid)
    font = ImageFont.truetype(font_path, lo)
    draw.text((W / 2, H / 2), inst.text, font=font, fill=inst.text_rgb, anchor="mm")
    return np.asarray(img)


def visible_quad(inst: TextInstance, pose: Pose, intr: Intrinsics, near: float = 0.05) -> np.ndarray | None:
    """Projected quad (4, 2) if all corners are in front of the camera and the board faces it, else None."""
    pix, depth = project(inst.corners_np, pose, intr)
    if np.any(depth <= near):
        return None
    c = inst.corners_np
    normal = np.cross(c[1] - c[0], c[3] - c[0])
    if np.dot(normal, pose.position - c[0]) >= 0:  # back-face
        return None
    return pix


def render_frame(
    scene: Scene, pose: Pose, background: np.ndarray | None = None, textures: dict[str, np.ndarray] | None = None
) -> np.ndarray:
    """Render all text boards at `pose` over `background` (or neutral grey). Painter's order by depth.

    Returns:
        RGB uint8 (H, W, 3).
    """
    intr = scene.intrinsics
    W, H = intr.width, intr.height
    frame = np.full((H, W, 3), 128, np.uint8) if background is None else cv2.resize(background, (W, H)).astype(np.uint8)
    textures = textures or {i.id: render_texture(i) for i in scene.instances}
    order = sorted(
        scene.instances, key=lambda i: -float(project(i.corners_np.mean(0, keepdims=True), pose, intr)[1][0])
    )
    for inst in order:
        quad = visible_quad(inst, pose, intr)
        if quad is None or not _overlaps_frame(quad, W, H):
            continue
        tex = textures[inst.id]
        th, tw = tex.shape[:2]
        src = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
        warped = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.ones((th, tw), np.uint8), M, (W, H), flags=cv2.INTER_NEAREST).astype(bool)
        frame[mask] = warped[mask]
    return frame


def _overlaps_frame(quad: np.ndarray, W: int, H: int) -> bool:
    if np.max(np.abs(quad)) > 1e5:
        return False
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    return x1 > 0 and y1 > 0 and x0 < W and y0 < H


def board_from_pixels(
    center_px: tuple[float, float],
    depth: float,
    width: float,
    aspect: float,
    yaw_deg: float,
    pose: Pose,
    intr: Intrinsics,
) -> tuple[tuple[float, float, float], ...]:
    """Build a world quad for a board whose centre projects to `center_px` at z-depth `depth`.

    Args:
        width: board width in world units; height = width / aspect.
        yaw_deg: board rotation about world y; 0 faces the start camera.
    """
    center = unproject(np.array([center_px], dtype=np.float64), np.array([depth]), pose, intr)[0]
    yaw = np.deg2rad(pose.yaw + yaw_deg)
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    down = np.array([0.0, 1.0, 0.0])
    hw, hh = width / 2, width / aspect / 2
    corners = [center - right * hw - down * hh, center + right * hw - down * hh]
    corners += [center + right * hw + down * hh, center - right * hw + down * hh]
    return tuple((float(c[0]), float(c[1]), float(c[2])) for c in corners)


def text_height_px(inst: TextInstance, pose: Pose, intr: Intrinsics) -> float:
    """Apparent board height in pixels (0 if not visible). Text cap height is roughly half of this."""
    quad = visible_quad(inst, pose, intr)
    if quad is None:
        return 0.0
    return float((np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2)
