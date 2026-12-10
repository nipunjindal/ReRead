"""Seed-image filtering: keep only backgrounds and composited seeds that make a fair test.

A background is rejected when it already contains text or pseudo-text (that would be confused with model
hallucination), is blurry, badly exposed, featureless, or a near-duplicate of one already accepted. A composited
seed is rejected unless OCR reads every seeded instance exactly and finds no other confident text: if the seed
frame itself is not perfectly legible, nothing downstream can be attributed to the world model.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from reread.metrics import EvalConfig, associate
from reread.ocr import OcrEngine, OcrRead, cer, ned
from reread.scene import Scene, Script, visible_quad

log = logging.getLogger(__name__)
ALL_SCRIPTS: tuple[Script, ...] = ("latin", "han", "devanagari", "arabic")


@dataclass(frozen=True)
class FilterConfig:
    min_size: tuple[int, int] = (640, 352)  # source must be at least this large (w, h)
    min_sharpness: float = 40.0  # variance of the Laplacian at 640x352
    luma_range: tuple[float, float] = (40.0, 215.0)
    max_clipped: float = 0.30  # fraction of pixels at 0-3 or 252-255 (bright sky alone is fine)
    min_edge_density: float = 0.012  # Canny edge fraction; rejects blank, featureless images
    text_conf: float = 0.5  # any read at or above this with >= text_min_len chars means "has text"
    text_min_len: int = 2
    dup_hamming: int = 5  # 64-bit dHash distance under which two backgrounds are duplicates
    seed_extra_ned: float = 0.5  # seed reads farther than this from every seeded string are stray text


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reasons: tuple[str, ...]
    stats: dict[str, Any] = field(default_factory=dict)


def dhash(img: np.ndarray) -> int:
    """64-bit difference hash of an RGB image."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def image_stats(img: np.ndarray) -> dict[str, float]:
    """Sharpness, exposure and detail of an RGB uint8 image already resized to evaluation resolution."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return {
        "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var()),
        "luma": float(g.mean()),
        "clipped": float(((g <= 3) | (g >= 252)).mean()),
        "edge_density": float((cv2.Canny(g, 100, 200) > 0).mean()),
    }


def text_reads(img: np.ndarray, ocr: OcrEngine, scripts: tuple[Script, ...], cfg: FilterConfig) -> list[OcrRead]:
    return [
        r
        for s in scripts
        for r in ocr.read(img, s)
        if r.conf >= cfg.text_conf and len(r.text.strip()) >= cfg.text_min_len
    ]


def check_background(
    img: np.ndarray, source_size: tuple[int, int], ocr: OcrEngine, cfg: FilterConfig = FilterConfig()
) -> Verdict:
    """Judge one background (RGB uint8 at evaluation resolution); `source_size` is the original (w, h)."""
    st: dict[str, Any] = image_stats(img)
    reasons = []
    if source_size[0] < cfg.min_size[0] or source_size[1] < cfg.min_size[1]:
        reasons.append(f"too small {source_size}")
    if st["sharpness"] < cfg.min_sharpness:
        reasons.append(f"blurry ({st['sharpness']:.0f})")
    if not cfg.luma_range[0] <= st["luma"] <= cfg.luma_range[1]:
        reasons.append(f"exposure ({st['luma']:.0f})")
    if st["clipped"] > cfg.max_clipped:
        reasons.append(f"clipped ({st['clipped']:.2f})")
    if st["edge_density"] < cfg.min_edge_density:
        reasons.append(f"featureless ({st['edge_density']:.3f})")
    reads = text_reads(img, ocr, ALL_SCRIPTS, cfg) if not reasons else []
    if reads:
        reasons.append("contains text: " + ", ".join(sorted({r.text for r in reads}))[:120])
    st["text"] = [r.text for r in reads]
    return Verdict(not reasons, tuple(reasons), st)


def dedupe(hashes: list[int], cfg: FilterConfig = FilterConfig()) -> list[bool]:
    """Greedy keep-first: True where the image is not a near-duplicate of an earlier kept one."""
    kept: list[int] = []
    out = []
    for h in hashes:
        dup = any((h ^ k).bit_count() <= cfg.dup_hamming for k in kept)
        out.append(not dup)
        if not dup:
            kept.append(h)
    return out


def check_seed(scene: Scene, seed_img: np.ndarray, ocr: OcrEngine, cfg: FilterConfig = FilterConfig()) -> Verdict:
    """A seed passes only if OCR reads every seeded instance exactly and no other confident text is present."""
    scripts = tuple(dict.fromkeys(i.script for i in scene.instances))
    reads = [r for s in scripts for r in ocr.read(seed_img, s)]
    quads = {i.id: visible_quad(i, scene.start, scene.intrinsics) for i in scene.instances}
    matched = associate(reads, scene, quads, EvalConfig())
    reasons = []
    for inst in scene.instances:
        r = matched.get(inst.id)
        if r is None or cer(r.text, inst.text, inst.script) > 0:
            reasons.append(f"{inst.text!r} read as {r.text if r else None!r}")
    gts = [(i.text, i.script) for i in scene.instances]
    boards = [q.astype(np.float32) for q in quads.values() if q is not None]
    stray = [
        r.text
        for r in reads
        if r.conf >= cfg.text_conf
        and len(r.text.strip()) >= cfg.text_min_len
        and all(ned(r.text, t, s) > cfg.seed_extra_ned for t, s in gts)
        and not any(cv2.pointPolygonTest(q, tuple(map(float, r.center)), False) >= 0 for q in boards)
    ]
    if stray:
        reasons.append(f"stray text {sorted(set(stray))[:5]}")
    return Verdict(not reasons, tuple(reasons), {"stray": stray})
