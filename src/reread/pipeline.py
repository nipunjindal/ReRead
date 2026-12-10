"""End-to-end ReRead pipeline: seeds -> jobs -> (your model) -> score. Used by `reread.cli`.

Run directory layout:
    RUN/scenes/<scene>.{png,json}                    seed image + ground truth (strings, fonts, 3D board corners)
    RUN/filter/{backgrounds,seeds}.jsonl             filter verdicts with reasons
    RUN/jobs_<model>.jsonl                           one line per (scene, eval, seed): the action script
    RUN/rollouts/<model>/<scene>__<eval>__seed<k>.{mp4,npy}   your model's output video
    RUN/results/<model>__<ocr>/                      OCR cache, per-frame records, summaries, report.md
"""

import hashlib
import io
import json
import logging
import math
import multiprocessing
import os
import random
import tarfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

from reread.adapters import Adapter, MatrixGame2Adapter, PoseAdapter, get_adapter
from reread.diagnostics import YawTrack, content_shift, estimate_yaw, scene_similarity
from reread.evals import EVALS, build_traj, resolve
from reread.filtering import FilterConfig, check_background, check_seed, dedupe, dhash
from reread.geometry import Intrinsics, Pose
from reread.metrics import METRIC_VERSION, EvalConfig, false_text_rate, score_rollout, summarize, to_rows
from reread.ocr import OcrEngine, OcrName, OcrRead, get_ocr, ocr_fingerprint
from reread.report import scene_splits
from reread.scene import Scene, render_frame, render_texture
from reread.seeds import make_scene, pilot_specs
from reread.trajectory import Trajectory

log = logging.getLogger(__name__)
INTR = Intrinsics(640, 352)
# Scene-neutral on purpose: mentioning streets or signs biases revisit content and hallucinated text.
NEUTRAL_PROMPT = "A first-person camera moving smoothly through the scene. Realistic, sharp, stable lighting."
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def fit_to_eval(img: np.ndarray) -> np.ndarray:
    """Centre-crop to the evaluation aspect ratio and resize to 640x352 RGB uint8."""
    img = img[..., :3]
    h, w = img.shape[:2]
    target = INTR.width / INTR.height
    nw = min(w, int(h * target))
    nh = int(nw / target)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    return cv2.resize(img[y0 : y0 + nh, x0 : x0 + nw], (INTR.width, INTR.height), interpolation=cv2.INTER_AREA)


def load_bg(path: Path) -> np.ndarray:
    return fit_to_eval(iio.imread(path))


def synthetic_background(rng: random.Random) -> np.ndarray:
    """Text-free procedural backdrop (floor, wall, blocks) for smoke tests without real images."""
    h, w = 704, 1280
    top = np.array([rng.randint(120, 200) for _ in range(3)], dtype=np.float32)
    bot = np.array([rng.randint(40, 110) for _ in range(3)], dtype=np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = (top * (1 - t) + bot * t) * np.ones((1, w, 1), np.float32)
    horizon = h // 2
    for k in range(-20, 21):  # floor tiles converging to the horizon
        cv2.line(img, (w // 2 + k * 40, horizon), (w // 2 + k * 260, h), (90.0, 90.0, 90.0), 2)
    for y in np.geomspace(4, h - horizon, 12):
        cv2.line(img, (0, horizon + int(y)), (w, horizon + int(y)), (90.0, 90.0, 90.0), 2)
    for _ in range(60):
        x0, y0 = rng.randint(0, w - 40), rng.randint(0, h - 40)
        col = tuple(float(rng.randint(30, 220)) for _ in range(3))
        cv2.rectangle(img, (x0, y0), (x0 + rng.randint(20, 160), y0 + rng.randint(20, 140)), col, -1)
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def filter_backgrounds(bg_paths: list[Path], ocr: OcrEngine, cfg: FilterConfig | None = None) -> list[dict]:
    """Verdict per background; `ok` already accounts for near-duplicates of earlier accepted images."""
    cfg = cfg or FilterConfig()
    rows, hashes = [], []
    for p in bg_paths:
        raw = iio.imread(p)
        img = fit_to_eval(raw)
        v = check_background(img, (raw.shape[1], raw.shape[0]), ocr, cfg)
        rows.append({"path": str(p), "ok": v.ok, "reasons": list(v.reasons), **v.stats})
        hashes.append(dhash(img))
    ok_idx = [i for i, r in enumerate(rows) if r["ok"]]
    for i, unique in zip(ok_idx, dedupe([hashes[i] for i in ok_idx], cfg)):
        if not unique:
            rows[i] = {**rows[i], "ok": False, "reasons": ["near-duplicate"]}
    for r in rows:
        log.info("%s %s %s", "keep" if r["ok"] else "drop", Path(r["path"]).name, "; ".join(r["reasons"]))
    return rows


def make_seeds(run: Path, bg_dir: Path | None, n: int, ocr_name: OcrName, synthetic: int = 8) -> int:
    """Filter backgrounds, compose `n` scenes, keep only seeds whose text OCR reads exactly. Returns scenes written."""
    ocr = get_ocr(ocr_name)
    (run / "scenes").mkdir(parents=True, exist_ok=True)
    (run / "filter").mkdir(exist_ok=True)
    if bg_dir is None:
        bg_dir = run / "backgrounds"
        bg_dir.mkdir(exist_ok=True)
        rng = random.Random(1)
        for k in range(synthetic):
            iio.imwrite(bg_dir / f"synth_{k:03d}.png", synthetic_background(rng))
    paths = sorted(p for p in bg_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    verdicts = filter_backgrounds(paths, ocr)
    _write_jsonl(run / "filter" / "backgrounds.jsonl", verdicts)
    clean = [Path(v["path"]).resolve() for v in verdicts if v["ok"]]
    log.info("backgrounds: %d/%d pass the filter", len(clean), len(paths))
    assert clean, "no background passed the filter; see RUN/filter/backgrounds.jsonl"
    rng = random.Random(0)
    seed_rows, written, cursor = [], 0, 0
    for i, spec in enumerate(pilot_specs(n)):
        for attempt in range(len(clean)):
            bg = clean[
                (cursor + attempt) % len(clean)
            ]  # each background is tried by at most one scene until wrap-around
            scene = make_scene(f"s{i:03d}", rng, spec, INTR, str(bg))
            seed_img = render_frame(scene, scene.start, load_bg(bg))
            v = check_seed(scene, seed_img, ocr)
            seed_rows.append({"scene": scene.id, "background": str(bg), "ok": v.ok, "reasons": list(v.reasons)})
            if v.ok:
                # The fitted background travels with the scene (relative path) so the oracle works after `pack`.
                iio.imwrite(run / "scenes" / f"{scene.id}_bg.png", load_bg(bg))
                # Alternating splits keep dev and test balanced over seed specs (scripts, sign counts, non-words).
                split = "test" if i % 2 else "dev"
                scene = replace(
                    scene,
                    background=f"{scene.id}_bg.png",
                    meta=scene.meta | {"background_source": bg.name, "split": split},
                )
                iio.imwrite(run / "scenes" / f"{scene.id}.png", seed_img)
                (run / "scenes" / f"{scene.id}.json").write_text(scene.to_json())
                written += 1
                break
            log.info("reject seed %s on %s: %s", scene.id, bg.name, "; ".join(v.reasons))
        cursor += attempt + 1
    _write_jsonl(run / "filter" / "seeds.jsonl", seed_rows)
    log.info("wrote %d/%d scenes", written, n)
    return written


def job_controls(adapter: Adapter, traj: Trajectory) -> dict:
    """Every control representation a model might need; each per-frame list has one row per output frame."""
    fps = adapter.frames_per_step
    poses = PoseAdapter(adapter.name, fps).frame_poses(traj)
    keys = {"none": [0, 0, 0, 0], "forward": [1, 0, 0, 0], "back": [0, 1, 0, 0], "left": [0, 0, 1, 0]}
    keys["right"] = [0, 0, 0, 1]
    frame_actions = [{"keys_wasd": [0, 0, 0, 0], "dyaw_deg": 0.0, "dpitch_deg": 0.0}]
    for s in traj.steps:
        a = {"keys_wasd": keys[s.action.move], "dyaw_deg": s.action.yaw / fps, "dpitch_deg": s.action.pitch / fps}
        frame_actions += [a] * fps
    out = {
        "frames_per_step": fps,
        "n_frames": len(poses),
        "actions": [{"move": s.action.move, "yaw_deg": s.action.yaw, "pitch_deg": s.action.pitch} for s in traj.steps],
        "frame_actions": frame_actions,
        "poses": poses,
        "prompt": NEUTRAL_PROMPT,
    }
    match adapter:
        case MatrixGame2Adapter():
            kb, ms, _ = adapter.controls(traj)
            out |= {"keyboard": kb, "mouse": ms}
    return out


def write_jobs(run: Path, model: str, evals: str, seeds: int, extra_seed_scenes: int | None = None) -> Path:
    """Write RUN/jobs_<model>.jsonl: one job per (scene, eval, generation seed).

    Args:
        seeds: generation seeds per job.
        extra_seed_scenes: if set, seeds >= 1 are only generated for the first N scenes (a seed-variance subset).
    """
    adapter = get_adapter(model)
    lines = []
    for k, sp in enumerate(sorted((run / "scenes").glob("*.json"))):
        scene = Scene.from_json(sp.read_text())
        n_seeds = seeds if extra_seed_scenes is None or k < extra_seed_scenes else 1
        for ev in resolve(evals):
            controls = job_controls(adapter, build_traj(ev.name, scene.start, adapter.speed))
            for seed in range(n_seeds):
                rollout = run / "rollouts" / adapter.name / f"{scene.id}__{ev.name}__seed{seed}.mp4"
                job = {"scene": scene.id, "eval": ev.name, "seed": seed, "image": str(sp.with_suffix(".png").resolve())}
                lines.append(json.dumps({**job, "out": str(rollout.resolve()), **controls}))
    dst = run / f"jobs_{adapter.name}.jsonl"
    dst.write_text("\n".join(lines))
    log.info("wrote %d jobs to %s", len(lines), dst)
    return dst


def oracle_frame(scene: Scene, pose: Pose, bg: np.ndarray) -> np.ndarray:
    """Perfect-world frame: seed background re-projected by the exact rotation homography, boards re-rendered.

    Translation is ignored for the background (no depth), so this is exact only for rotation-only trajectories.
    """
    K = INTR.K
    R = pose.rotation() @ scene.start.rotation().T
    H = K @ R @ np.linalg.inv(K)
    warped = cv2.warpPerspective(bg, H, (INTR.width, INTR.height), borderMode=cv2.BORDER_CONSTANT)
    return render_frame(scene, pose, warped)


def write_oracle(run: Path, evals: str) -> None:
    """Noise-floor rollouts (a 'perfect' world model) in the same layout as model rollouts."""
    adapter = get_adapter("oracle")
    for sp in sorted((run / "scenes").glob("*.json")):
        scene = Scene.from_json(sp.read_text())
        assert scene.background is not None
        bg = load_bg(sp.parent / scene.background)  # relative to the scene file; absolute paths pass through
        for ev in resolve(evals):
            traj = build_traj(ev.name, scene.start, adapter.speed)
            frames = [oracle_frame(scene, p, bg) for p in traj.poses]
            video = np.stack([frames[0]] + [f for f in frames[1:] for _ in range(adapter.frames_per_step)])
            dst = run / "rollouts" / "oracle" / f"{scene.id}__{ev.name}__seed0.npy"
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.save(dst, video)
    log.info("oracle rollouts written")


def load_video(path: Path) -> np.ndarray:
    """(T, 352, 640, 3) uint8 from .npy or any video imageio can read; other sizes are centre-cropped/resized."""
    video = np.load(path, mmap_mode="r") if path.suffix == ".npy" else iio.imread(path)
    if video.shape[1:3] == (INTR.height, INTR.width):
        return video
    return np.stack([fit_to_eval(np.asarray(f)) for f in video])


def find_rollouts(run: Path, model: str) -> list[Path]:
    """One file per rollout stem, preferring .npy over video."""
    by_stem: dict[str, Path] = {}
    for p in sorted((run / "rollouts" / model).iterdir()):
        is_rollout = p.suffix in (".npy", ".mp4", ".webm", ".mkv", ".avi") and p.stem.count("__") == 2
        if is_rollout and (p.stem not in by_stem or p.suffix == ".npy"):
            by_stem[p.stem] = p
    return list(by_stem.values())


def _ocr_frames(ocr: OcrEngine, frames: list[np.ndarray], scene: Scene) -> list[list[OcrRead]]:
    scripts = list(dict.fromkeys(i.script for i in scene.instances))
    return [_dedupe([r for s in scripts for r in ocr.read(f, s)]) for f in frames]


def _dedupe(reads: list[OcrRead]) -> list[OcrRead]:
    """Drop near-duplicate boxes from multiple script passes, keeping the most confident."""
    keep: list[OcrRead] = []
    for r in sorted(reads, key=lambda r: -r.conf):
        if all(np.linalg.norm(r.center - k.center) > 0.5 * max(r.height, 1) or r.text != k.text for k in keep):
            keep.append(r)
    return keep


def _load_reads(path: Path) -> dict[str, list[list[OcrRead]]]:
    return {
        k: [[OcrRead(t, c, tuple((float(x), float(y)) for x, y in q)) for t, c, q in f] for f in v]
        for k, v in json.loads(path.read_text()).items()
    }


def _save_reads(path: Path, reads: dict[str, list[list[OcrRead]]]) -> None:
    """Atomic write: parallel workers may compute the same shared reference cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = {k: [[(r.text, r.conf, r.quad) for r in f] for f in v] for k, v in reads.items()}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(enc, ensure_ascii=False))
    tmp.replace(path)


def _score_one(job: tuple[str, str, OcrName, str]) -> tuple[list, list, dict, dict]:
    run_s, model, ocr_name, path_s = job
    run, path = Path(run_s), Path(path_s)
    adapter = get_adapter(model)
    cfg = EvalConfig()
    res_dir = run / "results" / f"{model}__{ocr_name}"
    scene_id, ev_name, seed = path.stem.split("__")
    scene = Scene.from_json((run / "scenes" / f"{scene_id}.json").read_text())
    traj = build_traj(ev_name, scene.start, adapter.speed)
    video = load_video(path)
    idx = [k * adapter.frames_per_step for k in range(len(traj.poses))]
    idx = [i for i in idx if i < len(video)]
    model_frames = [np.asarray(video[i]) for i in idx]
    textures = {i.id: render_texture(i) for i in scene.instances}
    ref_frames = [render_frame(scene, traj.poses[k], None, textures) for k in range(len(idx))]
    cache = res_dir / "ocr" / f"{path.stem}.json"
    # Reference renders depend only on (scene, eval, speed), so their OCR is shared by every model and seed.
    ref_cache = run / "ref_ocr" / ocr_name / f"{scene_id}__{ev_name}__speed{adapter.speed}.json"
    reads = _load_reads(cache) if cache.exists() else {}
    regenerate_model = len(reads.get("model", [])) != len(model_frames)
    if regenerate_model:
        ocr = get_ocr(ocr_name)
        seed_img = load_bg(run / "scenes" / f"{scene_id}.png")
        reads = {"seed": _ocr_frames(ocr, [seed_img], scene), "model": _ocr_frames(ocr, model_frames, scene)}
        _save_reads(cache, reads)
    reference = _load_reads(ref_cache) if ref_cache.exists() else {}
    if len(reference.get("ref", [])) != len(traj.poses):
        all_ref = [render_frame(scene, p, None, textures) for p in traj.poses]
        _save_reads(ref_cache, {"ref": _ocr_frames(get_ocr(ocr_name), all_ref, scene)})
    reads["ref"] = _load_reads(ref_cache)["ref"][: len(idx)]
    lexicon = tuple(r.text for r in reads["seed"][0] if r.conf >= cfg.conf_min)
    spec = EVALS[ev_name]
    # Image-based estimates need smooth video; the oracle is stepped (each pose held), so it uses the known poses.
    shift = None if model == "oracle" else content_shift(np.asarray(video))
    anchor_shift = None
    if spec.camera == "static" and model == "oracle":
        anchor_shift = np.zeros((len(idx), 2))
    elif spec.camera != "translation" and shift is not None:
        # A scored frame's shift is unusable if any step since the previous scored frame was unreliable.
        bad = np.cumsum(~shift.reliable)[idx]
        anchor_shift = shift.shift[idx].copy()
        anchor_shift[np.diff(bad, prepend=0) > 0] = np.nan
    records, false_reads = score_rollout(scene, traj, reads["model"], reads["ref"], cfg, lexicon, anchor_shift)
    summ = summarize(records, cfg)
    ftr = false_text_rate(false_reads)
    tag = {"scene": scene_id, "traj": ev_name, "seed": seed, "model": model}
    revisit_step = next((k for k, ph in enumerate(traj.phases) if ph == "revisit"), None)
    yaw = {"yaw_final_error": math.nan, "yaw_peak_ratio": math.nan, "yaw_revisit_error": math.nan}
    # Return gate (rotation evals only: under translation, parallax corrupts the yaw estimate). None = ungated.
    returned: bool | None = True if model == "oracle" and spec.camera == "rotation" else None
    if shift is not None:
        cmd = adapter.commanded_yaw(traj)
        est = estimate_yaw(shift, INTR)
        yt = YawTrack(cmd[: len(est)], est)
        yaw = {"yaw_final_error": yt.final_error, "yaw_peak_ratio": yt.peak_ratio, "yaw_revisit_error": math.nan}
        if revisit_step is not None and spec.camera == "rotation":
            err = yt.error_at(min(revisit_step * adapter.frames_per_step, len(est) - 1))
            travel = float(np.abs(np.diff(cmd)).sum())
            tol = max(cfg.return_tol_deg, cfg.return_tol_frac * travel)
            yaw["yaw_revisit_error"] = err
            returned = bool(yt.peak_ratio >= cfg.turn_min_ratio and abs(err) <= tol)
    diag = {
        **tag,
        **yaw,
        "returned": returned,  # revisit gate: the camera turned away and came back (None: eval has no revisit)
        "scene_sim_end": scene_similarity(model_frames[0], model_frames[-1]),
        "ref_scene_sim_end": scene_similarity(ref_frames[0], ref_frames[-1]),
    }
    side_path = res_dir / "side_by_side" / f"{path.stem}.mp4"
    if not side_path.exists() or regenerate_model:
        side_path.parent.mkdir(parents=True, exist_ok=True)
        side = [np.concatenate([m, r], 1) for m, r in zip(model_frames, ref_frames)]
        iio.imwrite(side_path, np.stack(side), fps=6)
    log.info("%s %s", path.stem, [(s.gt, round(s.readable_cer, 3)) for s in summ])
    return (
        [{**tag, **r} for r in to_rows(records)],
        [{**tag, **s, "false_text_per100": ftr} for s in to_rows(summ)],
        {**tag, "false_text_per100": ftr, "examples": [r.text for r in false_reads if r][:10]},
        diag,
    )


def score(run: Path, model: str, ocr_name: OcrName, workers: int) -> Path:
    """OCR (cached per rollout) + metrics for every rollout of `model`; returns the results directory."""
    res_dir = run / "results" / f"{model}__{ocr_name}"
    res_dir.mkdir(parents=True, exist_ok=True)
    rollouts = find_rollouts(run, model)
    assert rollouts, f"no rollouts in {run / 'rollouts' / model}"
    missing: list[str] = []
    if (run / f"jobs_{model}.jsonl").exists():
        delivery = validate(run, model)
        assert not (delivery.short or delivery.unreadable), "invalid rollouts:\n" + "\n".join(delivery.problems())
        missing = delivery.missing
        if missing:
            log.warning(
                "%d/%d jobs have no rollout; scoring the rest (listed in meta.json)", len(missing), delivery.n_expected
            )
    jobs = [(str(run), model, ocr_name, str(p)) for p in rollouts]
    threads = str(max(1, (os.cpu_count() or 8) // max(workers, 1)))
    for var in ("REREAD_OCR_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, threads)  # spawned workers inherit these; Paddle/oneDNN otherwise use all cores
    if workers <= 1:
        results = [_score_one(j) for j in jobs]
    else:
        pool = multiprocessing.get_context("spawn").Pool(workers)
        results = pool.map(_score_one, jobs, chunksize=1)
        pool.close()  # not terminate(): Paddle workers print a fatal-error banner on SIGTERM
        pool.join()
    _write_jsonl(res_dir / "records.jsonl", [r for res in results for r in res[0]])
    _write_jsonl(res_dir / "summary.jsonl", [s for res in results for s in res[1]])
    _write_jsonl(res_dir / "false_text.jsonl", [res[2] for res in results])
    _write_jsonl(res_dir / "diagnostics.jsonl", [res[3] for res in results])
    meta = run_meta(run, model, ocr_name, len(results), missing)
    (res_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log.info("scored %d rollouts -> %s", len(results), res_dir)
    return res_dir


@dataclass(frozen=True)
class Delivery:
    """Result of checking a model's rollouts against its job file (the rollout contract)."""

    n_expected: int
    missing: list[str]
    short: list[str]  # fewer frames than the job asked for
    unreadable: list[str]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.short or self.unreadable)

    def problems(self) -> list[str]:
        return (
            [f"missing {m}" for m in self.missing]
            + [f"short {m}" for m in self.short]
            + [f"unreadable {m}" for m in self.unreadable]
        )


def validate(run: Path, model: str) -> Delivery:
    """Check every job in RUN/jobs_MODEL.jsonl has a decodable rollout with at least the requested frames."""
    jobs_path = run / f"jobs_{model}.jsonl"
    assert jobs_path.exists(), f"{jobs_path} not found; run `reread jobs --run {run} --model {model}` first"
    jobs = [json.loads(line) for line in jobs_path.read_text().splitlines() if line.strip()]
    have = {p.stem: p for p in find_rollouts(run, model)} if (run / "rollouts" / model).exists() else {}
    missing, short, unreadable = [], [], []
    for job in jobs:
        stem = f"{job['scene']}__{job['eval']}__seed{job['seed']}"
        path = have.get(stem)
        if path is None:
            missing.append(stem)
            continue
        n = _frame_count(path)
        if n is None:
            unreadable.append(stem)
        elif n < job["n_frames"]:
            short.append(f"{stem} ({n}/{job['n_frames']} frames)")
    return Delivery(len(jobs), missing, short, unreadable)


def _frame_count(path: Path) -> int | None:
    try:
        if path.suffix == ".npy":
            arr = np.load(path, mmap_mode="r")
            valid = arr.ndim == 4 and arr.shape[-1] == 3 and arr.dtype == np.uint8 and all(arr.shape)
            return int(arr.shape[0]) if valid else None
        n = 0
        for frame in iio.imiter(path):
            if frame.ndim != 3 or frame.shape[-1] != 3 or not all(frame.shape):
                return None
            n += 1
        return n or None
    except (OSError, ValueError, EOFError, RuntimeError):
        return None


def scenes_fingerprint(run: Path, keep: set[str] | None = None) -> dict:
    """sha256 of every seed-scene file (optionally only scenes in `keep`), tying results to the exact scene set."""
    files = sorted(
        p
        for p in (run / "scenes").iterdir()
        if p.suffix in (".json", ".png") and (keep is None or p.name.split(".")[0].removesuffix("_bg") in keep)
    )
    per_file = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    total = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in per_file.items()).encode()).hexdigest()
    return {"n_scenes": sum(p.suffix == ".json" for p in files), "sha256": total, "files": per_file}


def pack(run: Path, out: Path, split: str | None = None) -> Path:
    """Shareable scene set: scenes/ + MANIFEST.json (versions, eval suite, checksums) as a .tar.gz.

    With `split`, only that split's scenes are packed (release "dev", keep "test" private for the leaderboard).
    """
    keep = {k for k, v in scene_splits(run).items() if v == split} if split else None
    assert keep is None or keep, f"no scenes in split {split!r}"
    fp = scenes_fingerprint(run, keep)
    for name in fp["files"]:
        if not name.endswith(".json"):
            continue
        scene = Scene.from_json((run / "scenes" / name).read_text())
        bg = Path(scene.background) if scene.background else None
        assert bg is not None and not bg.is_absolute() and bg.as_posix() in fp["files"], (
            f"{name} needs a bundled relative background; regenerate seeds before packing"
        )
    manifest = {
        "name": run.name,
        "split": split or "all",
        "reread_version": version("reread"),
        "metric_version": METRIC_VERSION,
        "evals": {ev.name: {"suite": ev.suite, "camera": ev.camera} for ev in resolve("all")},
        "scenes": fp,
        "code_license": "MIT",
        "data_license": None,
        "license": "No dataset reuse license assigned; upstream background and model terms still apply.",
        "generation": json.loads((run / "generation.json").read_text()) if (run / "generation.json").exists() else None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for name in fp["files"]:
            tar.add(run / "scenes" / name, arcname=f"{run.name}/scenes/{name}")
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        info = tarfile.TarInfo(f"{run.name}/MANIFEST.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    log.info("packed %d scenes (sha256 %s) -> %s", fp["n_scenes"], fp["sha256"][:12], out)
    return out


def run_meta(run: Path, model: str, ocr_name: OcrName, n_rollouts: int, missing: list[str]) -> dict:
    """Everything needed to tell whether two result sets are comparable."""
    fp = scenes_fingerprint(run)
    jobs = run / f"jobs_{model}.jsonl"
    return {
        "reread_version": version("reread"),
        "metric_version": METRIC_VERSION,
        "scenes_sha256": fp["sha256"],
        "jobs_sha256": hashlib.sha256(jobs.read_bytes()).hexdigest() if jobs.exists() else None,
        "generation": json.loads((run / "generation.json").read_text()) if (run / "generation.json").exists() else None,
        "n_scenes": fp["n_scenes"],
        "missing_rollouts": missing,
        "eval_config": asdict(EvalConfig()),
        "model": model,
        "ocr": ocr_name,
        "ocr_models": ocr_fingerprint(ocr_name),
        "n_rollouts": n_rollouts,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
