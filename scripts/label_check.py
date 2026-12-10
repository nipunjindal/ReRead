#!/usr/bin/env python3
"""Blind transcription check for the pilot kill criterion.

    python scripts/label_check.py sheets --out RUN_DIR --model matrix-game-2 --ocr paddleocr --n 200
    python scripts/label_check.py agree  --out RUN_DIR --model matrix-game-2 --ocr paddleocr

`sheets` samples readable instance-frames stratified by metric outcome (correct / wrong / missing), crops the
rollout around the reference quad, and writes numbered contact sheets plus a manifest. Annotators transcribe each
crop without seeing the ground truth or OCR read into labels.jsonl ({"id": int, "text": str}; "" = no legible text,
"?" = unsure). `agree` compares human and metric outcomes (Cohen's kappa) per outcome class.
"""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reread.adapters import get_adapter
from reread.evals import build_traj
from reread.ocr import cer
from reread.scene import Scene, visible_quad

log = logging.getLogger("label_check")
CROP = (192, 96)
COLS, ROWS = 5, 5
Outcome = str  # "correct" | "wrong" | "missing"


def outcome(c: float, read: str, tau: float = 0.2) -> Outcome:
    match (read.strip() != "", c <= tau):
        case (False, _):
            return "missing"
        case (True, True):
            return "correct"
        case _:
            return "wrong"


def crop(frame: np.ndarray, quad: np.ndarray) -> np.ndarray:
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.6 + 16, (y1 - y0) * 1.8 + 16
    w = max(w, h * CROP[0] / CROP[1])
    h = w * CROP[1] / CROP[0]
    H, W = frame.shape[:2]
    a, b = int(max(0, cx - w / 2)), int(min(W, cx + w / 2))
    c, d = int(max(0, cy - h / 2)), int(min(H, cy + h / 2))
    return cv2.resize(frame[c:d, a:b], CROP, interpolation=cv2.INTER_CUBIC)


def cmd_sheets(args: argparse.Namespace) -> None:
    out = Path(args.out)
    res = out / "results" / f"{args.model}__{args.ocr}"
    rows = [json.loads(line) for line in (res / "records.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["readable"] and r["in_view"]]
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(outcome(r["cer"], r["read"]), []).append(r)
    rng = random.Random(0)
    per = args.n // max(1, len(by))
    sample = [r for k in sorted(by) for r in rng.sample(by[k], min(per, len(by[k])))]
    rng.shuffle(sample)
    log.info("strata %s -> %d sampled", {k: len(v) for k, v in by.items()}, len(sample))
    adapter = get_adapter(args.model)
    lab = res / "labels"
    lab.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=14)
    crops, manifest = [], []
    videos: dict[str, np.ndarray] = {}
    for i, r in enumerate(sample):
        stem = f"{r['scene']}__{r['traj']}__{r['seed']}"
        if stem not in videos:
            videos[stem] = np.load(out / "rollouts" / args.model / f"{stem}.npy", mmap_mode="r")
        scene = Scene.from_json((out / "scenes" / f"{r['scene']}.json").read_text())
        traj = build_traj(r["traj"], scene.start, adapter.speed)
        inst = next(x for x in scene.instances if x.id == r["instance"])
        quad = visible_quad(inst, traj.poses[r["frame"]], scene.intrinsics)
        assert quad is not None
        frame = np.asarray(videos[stem][r["frame"] * adapter.frames_per_step])
        crops.append(crop(frame, quad))
        manifest.append({"id": i, **{k: r[k] for k in ("scene", "traj", "frame", "instance", "gt", "script")}})
        manifest[-1] |= {"metric_outcome": outcome(r["cer"], r["read"]), "read": r["read"], "cer": r["cer"]}
    per_sheet = COLS * ROWS
    for s in range(0, len(crops), per_sheet):
        sheet = Image.new("RGB", (COLS * CROP[0], ROWS * (CROP[1] + 18)), "white")
        draw = ImageDraw.Draw(sheet)
        for j, c in enumerate(crops[s : s + per_sheet]):
            x, y = (j % COLS) * CROP[0], (j // COLS) * (CROP[1] + 18)
            sheet.paste(Image.fromarray(c), (x, y + 18))
            draw.text((x + 4, y + 1), f"#{s + j}", fill="black", font=font)
        sheet.save(lab / f"sheet_{s // per_sheet:02d}.png")
    (lab / "manifest.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest))
    log.info("wrote %d sheets to %s", -(-len(crops) // per_sheet), lab)


def kappa(a: list[str], b: list[str]) -> float:
    assert len(a) == len(b) and a
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in labels) / len(a) ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_agree(args: argparse.Namespace) -> None:
    lab = Path(args.out) / "results" / f"{args.model}__{args.ocr}" / "labels"
    man = {m["id"]: m for m in map(json.loads, (lab / "manifest.jsonl").read_text().splitlines())}
    labels = {x["id"]: x["text"] for x in map(json.loads, (lab / "labels.jsonl").read_text().splitlines())}
    pairs = []
    for i, text in labels.items():
        if text == "?":
            continue
        m = man[i]
        pairs.append((m["metric_outcome"], outcome(cer(text, m["gt"], m["script"]), text), m))
    metric, human = [p[0] for p in pairs], [p[1] for p in pairs]
    print(
        f"n={len(pairs)} (unsure={sum(t == '?' for t in labels.values())})  agreement={np.mean([a == b for a, b in zip(metric, human)]):.3f}  kappa={kappa(metric, human):.3f}"
    )
    mb, hb = [x == "correct" for x in metric], [x == "correct" for x in human]
    print(
        f"binary preserved/lost: agreement={np.mean([a == b for a, b in zip(mb, hb)]):.3f}  "
        f"kappa={kappa([str(x) for x in mb], [str(x) for x in hb]):.3f}"
    )
    print("confusion (metric -> human):", dict(Counter(zip(metric, human))))
    for k in sorted(set(metric)):
        sub = [(a, b) for a, b in zip(metric, human) if a == k]
        print(f"  {k:8s} n={len(sub):3d} human agrees {np.mean([a == b for a, b in sub]):.3f}")
    for a, b, m in pairs:
        if a != b:
            print(f"  #{m['id']:3d} gt={m['gt']!r} ocr={m['read']!r} human={labels[m['id']]!r} metric={a} human={b}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheets", "agree"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="matrix-game-2")
    ap.add_argument("--ocr", default="paddleocr")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    match args.cmd:
        case "sheets":
            cmd_sheets(args)
        case "agree":
            cmd_agree(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
