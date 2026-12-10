#!/usr/bin/env python3
"""Batch runner for NVIDIA SANA-WM (streaming). Runs inside the Sana venv, not the reread venv.

Usage:
    SANAWM_REPO=/path/Sana SANAWM_WEIGHTS=/path/SANA-WM_streaming \
        $SANAWM_REPO/.venv/bin/python scripts/sanawm_runner.py jobs.jsonl

Each line of jobs.jsonl: {"image": str, "prompt": str, "poses": [[x, y, z, yaw_deg, pitch_deg], ...],
"out": str, "seed": int}. Optional per-job "hfov_deg" (default $SANAWM_HFOV or 70) gives the input image's
horizontal FOV. Poses are one per output frame in ReRead's OpenCV world frame (x right, y down, z forward),
with R_c2w = Ry(yaw) @ Rx(pitch) exactly as in reread.geometry.Pose; poses[0] is the pose of the input image.
Writes `out` (.mp4, 16 fps) and `out` with .npy suffix: (len(poses), 352, 640, 3) uint8.

Env:
    SANAWM_REPO         Sana git checkout (with .venv).
    SANAWM_WEIGHTS      local snapshot of Efficient-Large-Model/SANA-WM_streaming
                        (sana_dit/, ltx2_causal_vae/, refiner_diffusers/, gemma3_12b/).
    SANAWM_HFOV         default input-image horizontal FOV in degrees (70).
    SANAWM_TRANS_SCALE  multiplier from ReRead world units to SANA-WM metres (1.0; ReRead units are metres).
    SANAWM_COMPILE      1 (default) torch.compile the refiner like the official script; 0 runs eager.
The stage-1 text encoder (Efficient-Large-Model/gemma-2-2b-it) is loaded via the HF cache.
"""

import json
import logging
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ["SANAWM_REPO"])
WEIGHTS = Path(os.environ["SANAWM_WEIGHTS"])
HFOV_DEG = float(os.environ.get("SANAWM_HFOV", "70"))
TRANS_SCALE = float(os.environ.get("SANAWM_TRANS_SCALE", "1.0"))
COMPILE = os.environ.get("SANAWM_COMPILE", "1") not in {"0", "false", "no", "off"}
sys.path.insert(0, str(REPO))
os.chdir(REPO)
os.environ.setdefault("DISABLE_XFORMERS", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import imageio.v3 as iio
import numpy as np
import pyrallis
import torch
from inference_video_scripts.wm.inference_sana_wm import (
    GenerationParams,
    InferenceConfig,
    RefinerSettings,
    SanaWMPipeline,
    resize_and_center_crop,
    transform_intrinsics_for_crop,
)
from inference_video_scripts.wm.inference_sana_wm_streaming import (
    DEFAULT_CONFIG,
    DEFAULT_DENOISING_STEP_LIST,
    DEFAULT_REFINER_KV_MAX_FRAMES,
    _apply_fast_defaults,
)
from PIL import Image

log = logging.getLogger("sanawm_runner")
H, W = 352, 640
FPS = 16
BLOCK = 3  # refiner_block_size; pixel frame count must be 8 * BLOCK * k + 1


def load_pipeline(device: torch.device) -> SanaWMPipeline:
    config = pyrallis.parse(config_class=InferenceConfig, config_path=str(DEFAULT_CONFIG), args=[])
    config.vae.vae_type = "LTX2VAE_diffusers_causal"
    config.vae.vae_pretrained = str(WEIGHTS / "ltx2_causal_vae")
    refiner = RefinerSettings(
        root=str(WEIGHTS / "refiner_diffusers"),
        gemma_root=str(WEIGHTS / "gemma3_12b"),
        sink_size=1,
        seed=42,
        block_size=BLOCK,
        kv_max_frames=DEFAULT_REFINER_KV_MAX_FRAMES,
    )
    pipe = SanaWMPipeline(
        config=config, model_path=str(WEIGHTS / "sana_dit" / "model.pt"), device=device, refiner=refiner
    )
    if COMPILE:
        pipe.refiner.transformer = torch.compile(
            pipe.refiner.transformer, mode="max-autotune-no-cudagraphs", dynamic=True
        )
    return pipe


def poses_to_c2w(poses: np.ndarray) -> np.ndarray:
    """ReRead poses -> SANA-WM camera-to-world matrices.

    Both use OpenCV axes (x right, y down, z forward) and c2w matrices; SANA-WM re-expresses every pose
    relative to frame 0 and expects metric translations, so only the scale factor is applied.

    Args:
        poses: (N, 5) float array of [x, y, z, yaw_deg, pitch_deg].

    Returns:
        (N, 4, 4) float32 camera-to-world matrices.
    """
    assert poses.ndim == 2 and poses.shape[1] == 5, poses.shape
    yaw, pitch = np.deg2rad(poses[:, 3]), np.deg2rad(poses[:, 4])
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    zero, one = np.zeros_like(yaw), np.ones_like(yaw)
    ry = np.stack([np.stack([cy, zero, sy], -1), np.stack([zero, one, zero], -1), np.stack([-sy, zero, cy], -1)], -2)
    rx = np.stack([np.stack([one, zero, zero], -1), np.stack([zero, cp, sp], -1), np.stack([zero, -sp, cp], -1)], -2)
    c2w = np.tile(np.eye(4), (len(poses), 1, 1))
    c2w[:, :3, :3] = ry @ rx
    c2w[:, :3, 3] = poses[:, :3] * TRANS_SCALE
    return c2w.astype(np.float32)


def model_trajectory(poses: np.ndarray) -> np.ndarray:
    """Build the (F, 4, 4) trajectory fed to SANA-WM for len(poses) output frames.

    SANA-WM conditions on the input image at c2w[0] and drops that frame from its output, so output frame i
    is rendered at c2w[i + 1]. We prepend poses[0] (the input image pose) so output i aligns with poses[i],
    then repeat the last pose up to the next valid length F = 8 * BLOCK * k + 1.
    """
    c2w = poses_to_c2w(poses)
    c2w = np.concatenate([c2w[:1], c2w], axis=0)
    stride = 8 * BLOCK
    n_total = max(stride + 1, math.ceil((len(c2w) - 1) / stride) * stride + 1)
    pad = np.repeat(c2w[-1:], n_total - len(c2w), axis=0)
    return np.concatenate([c2w, pad], axis=0)


def to_output_res(frames: np.ndarray) -> np.ndarray:
    """Center-crop (T, h, w, 3) to the W:H aspect, then resize to (T, H, W, 3)."""
    _, h, w, _ = frames.shape
    nw = min(w, round(h * W / H))
    nh = min(h, round(nw * H / W))
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    return np.stack([cv2.resize(f[y0 : y0 + nh, x0 : x0 + nw], (W, H), interpolation=cv2.INTER_AREA) for f in frames])


@torch.no_grad()
def run_job(pipe: SanaWMPipeline, job: dict, out: Path) -> np.ndarray:
    poses = np.asarray(job["poses"], dtype=np.float64)
    n_out = len(poses)
    c2w = model_trajectory(poses)
    image = Image.open(job["image"]).convert("RGB")
    cropped, src_size, resized_size, crop_offset = resize_and_center_crop(image)
    hfov = float(job.get("hfov_deg", HFOV_DEG))
    f = 0.5 * src_size[0] / math.tan(math.radians(hfov) / 2)
    intr = np.array([f, f, src_size[0] / 2, src_size[1] / 2], dtype=np.float32)
    intr = transform_intrinsics_for_crop(np.tile(intr, (len(c2w), 1)), src_size, resized_size, crop_offset)
    seed = int(job.get("seed", 0))
    pipe.refiner_settings.seed = seed
    params = GenerationParams(
        num_frames=len(c2w),
        fps=FPS,
        cfg_scale=1.0,
        flow_shift=8.0,
        seed=seed,
        negative_prompt="",
        sampling_algo="self_forcing",
        num_cached_blocks=2,
        sink_token=True,
        num_frame_per_block=3,
        denoising_step_list=[int(t) for t in DEFAULT_DENOISING_STEP_LIST.split(",")],
    )
    chunks: list[np.ndarray] = []
    pipe.generate_streaming(
        cropped,
        job["prompt"],
        c2w,
        intr,
        params,
        output_path=out.with_suffix(".native.mp4"),
        output_mode="cpu",
        decoded_chunk_callback=lambda frames, _base, _k: chunks.append(frames.copy()),
    )
    native = np.concatenate(chunks, axis=0)
    log.info(
        "native output: %d frames %dx%d @ %d fps (model trajectory %d poses, requested %d frames)",
        len(native),
        native.shape[2],
        native.shape[1],
        FPS,
        len(c2w),
        n_out,
    )
    assert len(native) >= n_out, (len(native), n_out)
    return to_output_res(native[:n_out])


def finished(out: Path, n_frames: int) -> bool:
    path = out.with_suffix(".npy")
    if not path.exists() or not out.exists():
        return False
    try:
        frames = np.load(path, mmap_mode="r")
        return (
            frames.ndim == 4
            and frames.dtype == np.uint8
            and frames.shape[0] >= n_frames
            and frames.shape[1:] == (H, W, 3)
        )
    except (OSError, ValueError, EOFError):
        return False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda")
    _apply_fast_defaults()
    jobs = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
    pipe = None
    for i, job in enumerate(jobs):
        out = Path(job["out"])
        if finished(out, job.get("n_frames", len(job["poses"]))):
            log.info("skip %s", out)
            continue
        pipe = pipe or load_pipeline(device)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        frames = run_job(pipe, job, out)
        dt = time.perf_counter() - t0
        temporary = out.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, frames, allow_pickle=False)
        temporary.replace(out.with_suffix(".npy"))
        iio.imwrite(out, frames, fps=FPS)
        log.info(
            "[%d/%d] %s frames=%d wall=%.1fs peak_alloc=%.1fGB",
            i + 1,
            len(jobs),
            out,
            len(frames),
            dt,
            torch.cuda.max_memory_allocated() / 1024**3,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
