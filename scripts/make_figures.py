"""README figures from a scored run: seed montage, failure gallery, CER-over-time curves.

    python scripts/make_figures.py --run RUN --out docs/img

Needs RUN/scenes, RUN/rollouts/<model>, and RUN/results/<model>__paddleocr (records + OCR cache) for the models
named in GALLERY and CURVE_MODELS.
"""

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reread.adapters import get_adapter
from reread.ocr import cer, dominant_script
from reread.pipeline import load_video
from reread.scene import FONT_DIR, Scene, visible_quad

matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = logging.getLogger("make_figures")

OCR = "paddleocr"
NAMES = {"oracle": "Oracle (perfect world)", "matrix-game-2": "Matrix-Game 2.0", "sana-wm": "SANA-WM"}
CAPTION_FONTS = {
    "latin": "NotoSans-Bold.ttf",
    "devanagari": "NotoSansDevanagari-Bold.ttf",
    "han": "NotoSansSC-Bold.otf",
    "arabic": "NotoSansArabic-Bold.ttf",
}
PANEL_W, PANEL_H, CAP_H, TITLE_H, PAD = 300, 150, 44, 34, 8
BG, INK, GREY = (255, 255, 255), (20, 20, 20), (110, 110, 110)


@dataclass(frozen=True)
class Example:
    """One gallery row: an instance in one rollout, shown at a few action steps."""

    title: str
    model: str
    scene: str
    eval: str
    instance: str
    steps: tuple[int, ...]
    full_frame_steps: tuple[int, ...] = ()  # show the whole frame (e.g. to expose text invented elsewhere)


GALLERY = (
    Example(
        "Static text persistence — Matrix-Game 2.0 (gap_control)",
        "matrix-game-2",
        "s007",
        "gap_control",
        "s007_t0",
        (0, 40, 60, 100),
    ),
    Example(
        "Short-gap text persistence — SANA-WM (glance_return)",
        "sana-wm",
        "s014",
        "glance_return",
        "s014_t2",
        (0, 4, 12, 24),
    ),
    Example(
        "Full-frame OCR — SANA-WM (glance_return)",
        "sana-wm",
        "s001",
        "glance_return",
        "s001_t0",
        (0, 10, 24),
        full_frame_steps=(10,),
    ),
    Example(
        "Non-Latin text persistence — SANA-WM, Devanagari (gap_control)",
        "sana-wm",
        "s007",
        "gap_control",
        "s007_t1",
        (0, 40, 60, 100),
    ),
    Example(
        "Short-gap text persistence — Matrix-Game 2.0 (glance_return)",
        "matrix-game-2",
        "s017",
        "glance_return",
        "s017_t0",
        (0, 4, 24),
    ),
)
CURVE_MODELS = ("oracle", "matrix-game-2", "sana-wm")
CURVE_EVALS = (("gap_control", "Camera held still"), ("glance_return", "Turn away 90° and back"))


def font(size: int, text: str = "") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / CAPTION_FONTS[dominant_script(text) or "latin"]), size)


def draw_mixed(draw: ImageDraw.ImageDraw, xy: tuple[int, int], parts: list[tuple[str, tuple[int, int, int]]]) -> None:
    """Draw caption parts left to right, each in the font of its own script."""
    x, y = xy
    for text, color in parts:
        f = font(15, text)
        draw.text((x, y), text, font=f, fill=color)
        x += int(draw.textlength(text, font=f))


def cer_color(c: float) -> tuple[int, int, int]:
    return (20, 150, 60) if c <= 0.2 else (220, 140, 0) if c <= 0.5 else (200, 30, 30)


def crop_box(quad: np.ndarray, w: int, h: int) -> tuple[int, int, int, int]:
    cx, cy = quad.mean(0)
    bw = max(float(np.ptp(quad[:, 0])) * 1.6, 220.0)
    bh = bw * PANEL_H / PANEL_W
    x0 = int(np.clip(cx - bw / 2, 0, w - bw))
    y0 = int(np.clip(cy - bh / 2, 0, h - bh))
    return x0, y0, int(x0 + bw), int(y0 + bh)


def panel(
    frame: np.ndarray,
    box: tuple[int, int, int, int] | None,
    quads: list[tuple[np.ndarray, tuple[int, int, int]]],
    head: str,
    parts: list[tuple[str, tuple[int, int, int]]],
) -> Image.Image:
    img = Image.fromarray(np.asarray(frame)).convert("RGB")
    d = ImageDraw.Draw(img)
    for q, color in quads:
        d.polygon([tuple(p) for p in q.tolist()], outline=color, width=3)
    if box is not None:
        img = img.crop(box)
    img = img.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (PANEL_W, PANEL_H + CAP_H), BG)
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((4, PANEL_H + 3), head, font=font(13), fill=GREY)
    draw_mixed(d, (4, PANEL_H + 21), parts)
    return out


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def gallery_row(run: Path, ex: Example, records: dict) -> Image.Image:
    scene = Scene.from_json((run / "scenes" / f"{ex.scene}.json").read_text())
    inst = next(i for i in scene.instances if i.id == ex.instance)
    adapter = get_adapter(ex.model)
    stem = f"{ex.scene}__{ex.eval}__seed0"
    directory = run / "rollouts" / ex.model
    lossless = directory / f"{stem}.npy"
    video = load_video(lossless if lossless.exists() else directory / f"{stem}.mp4")
    cache = json.loads((run / "results" / f"{ex.model}__{OCR}" / "ocr" / f"{stem}.json").read_text())
    seed_quad = visible_quad(inst, scene.start, scene.intrinsics)
    assert seed_quad is not None, f"{ex.instance} is not visible in the seed"
    box = crop_box(seed_quad, video.shape[2], video.shape[1])
    seed = np.asarray(Image.open(run / "scenes" / f"{ex.scene}.png").convert("RGB"))

    panels = [panel(seed, box, [], "seed image (ground truth)", [("“" + inst.text + "”", INK)])]
    seeded = [(i.text, i.script) for i in scene.instances]
    for k in ex.steps:
        frame = video[min(k * adapter.frames_per_step, len(video) - 1)]
        rec = records[(ex.model, ex.scene, ex.eval, ex.instance)].get(k, {})
        read, phase = rec.get("read") or "", rec.get("phase", "")
        reads = [(t, c, np.asarray(q, float)) for t, c, q in cache["model"][k]]
        quads = [(q, cer_color(cer(t, inst.text, inst.script))) for t, c, q in reads if t == read and read]
        full = k in ex.full_frame_steps
        if full:  # lexical differences are illustrative, not geometric association or failure-type labels
            invented = [
                (t, q) for t, c, q in reads if c >= 0.8 and t != read and min(cer(t, s, sc) for s, sc in seeded) > 0.5
            ]
            quads += [(q, (230, 0, 200)) for _, q in invented]
            parts = [
                ("other reads: ", GREY),
                ("“" + "”, “".join(dict.fromkeys(t for t, _ in invented)) + "”", (190, 0, 170)),
            ]
        elif read:
            parts = [("OCR: ", GREY), ("“" + read + "”", cer_color(cer(read, inst.text, inst.script)))]
        else:
            parts = [("OCR: nothing readable", (200, 30, 30))]
        where = "camera still" if ex.eval == "gap_control" and k else phase.replace("_", " ")
        panels.append(panel(frame, None if full else box, quads, f"step {k} · {where}", parts))

    w = PAD + len(panels) * (PANEL_W + PAD)
    row = Image.new("RGB", (w, TITLE_H + PANEL_H + CAP_H + PAD), BG)
    ImageDraw.Draw(row).text((PAD, 8), ex.title, font=font(18), fill=INK)
    for i, p in enumerate(panels):
        row.paste(p, (PAD + i * (PANEL_W + PAD), TITLE_H))
    return row


def stack(rows: list[Image.Image]) -> Image.Image:
    w = max(r.width for r in rows)
    out = Image.new("RGB", (w, sum(r.height for r in rows)), BG)
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out


def seeds_montage(run: Path, ids: list[str], cols: int = 4) -> Image.Image:
    tiles = []
    for sid in ids:
        scene = Scene.from_json((run / "scenes" / f"{sid}.json").read_text())
        img = Image.open(run / "scenes" / f"{sid}.png").convert("RGB").resize((320, 176), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (320, 176 + 26), BG)
        tile.paste(img, (0, 0))
        d = ImageDraw.Draw(tile)
        parts = [
            p for k, inst in enumerate(scene.instances) for p in ([("  ·  ", GREY)] if k else []) + [(inst.text, INK)]
        ]
        draw_mixed(d, (4, 180), parts)

        tiles.append(tile)
    rows = [tiles[i : i + cols] for i in range(0, len(tiles), cols)]
    out = Image.new("RGB", (cols * (320 + PAD) + PAD, len(rows) * (202 + PAD) + PAD), BG)
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            out.paste(t, (PAD + c * (320 + PAD), PAD + r * (202 + PAD)))
    return out


def cer_curves(run: Path, out: Path) -> None:
    """Mean CER per action step over reference-readable instance-frames, per model, with phase bands."""
    fig, axes = plt.subplots(1, len(CURVE_EVALS), figsize=(11, 3.4), sharey=True)
    for ax, (ev, label) in zip(axes, CURVE_EVALS, strict=True):
        phases: dict[int, str] = {}
        for m in CURVE_MODELS:
            per_step: dict[int, list[float]] = defaultdict(list)
            for r in load_jsonl(run / "results" / f"{m}__{OCR}" / "records.jsonl"):
                if r["traj"] == ev and r["readable"]:
                    per_step[r["frame"]].append(r["cer"])
                    phases[r["frame"]] = r["phase"]
            xs = np.arange(max(per_step) + 1)  # NaN where nothing was scorable, so lines break there
            ax.plot(xs, [np.mean(per_step[x]) if per_step[x] else np.nan for x in xs], label=NAMES[m], lw=2, marker=".")
        away = [k for k, ph in phases.items() if ph not in ("seed", "hold", "revisit")]
        if ev != "gap_control" and away:
            ax.axvspan(min(away), max(away), color="0.92", zorder=0)
            ax.text((min(away) + max(away)) / 2, 1.02, "camera turned away", ha="center", fontsize=9, color="0.4")
        ax.set_title(f"{ev}: {label}", fontsize=11)
        ax.set_xlabel("action step")
        ax.set_ylim(0, 1.08)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("CER (0 = exact, 1 = gone)")
    axes[-1].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", default=Path("docs/img"), type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    records: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for m in {ex.model for ex in GALLERY}:
        for r in load_jsonl(a.run / "results" / f"{m}__{OCR}" / "records.jsonl"):
            records[(m, r["scene"], r["traj"], r["instance"])][r["frame"]] = r

    seeds_montage(a.run, ["s003", "s004", "s007", "s008", "s009", "s013", "s014", "s017"]).save(
        a.out / "seeds.jpg", quality=88
    )
    stack([gallery_row(a.run, ex, records) for ex in GALLERY]).save(a.out / "failures.jpg", quality=88)
    cer_curves(a.run, a.out / "cer_curves.png")
    log.info("figures written to %s", a.out)


if __name__ == "__main__":
    main()
