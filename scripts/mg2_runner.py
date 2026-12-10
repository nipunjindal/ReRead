#!/usr/bin/env python3
"""Batch runner for Matrix-Game 2.0 (universal). Runs inside the Matrix-Game venv, not the reread venv.

Usage:
    MG2_REPO=/path/Matrix-Game/Matrix-Game-2 MG2_WEIGHTS=/path/Matrix-Game-2.0-weights \
        $MG2_REPO/.venv/bin/python scripts/mg2_runner.py jobs.jsonl

Each line of jobs.jsonl: {"image": str, "keyboard": [[W,S,A,D], ...], "mouse": [[pitch, yaw], ...],
"out": str, "seed": int}. keyboard/mouse have one row per output video frame (4 * (L - 1) + 1 frames).
Writes `out` (.mp4) and `out` with .npy suffix (T, H, W, 3) uint8.
"""

import json
import logging
import os
import sys
from pathlib import Path

REPO = Path(os.environ["MG2_REPO"])
WEIGHTS = Path(os.environ["MG2_WEIGHTS"])
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import imageio.v3 as iio
import numpy as np
import torch
from demo_utils.vae_block3 import VAEDecoderWrapper
from diffusers.utils import load_image
from einops import rearrange
from omegaconf import OmegaConf
from pipeline import CausalInferencePipeline
from safetensors.torch import load_file
from torchvision.transforms import v2
from utils.misc import set_seed
from utils.wan_wrapper import WanDiffusionWrapper
from wan.vae.wanx_vae import get_wanx_vae_wrapper

log = logging.getLogger("mg2_runner")
H, W = 352, 640
BLOCK = 3


def load_models(device: torch.device):
    config = OmegaConf.load(REPO / "configs/inference_yaml/inference_universal.yaml")
    config.pop("mode")
    generator = WanDiffusionWrapper(**getattr(config, "model_kwargs", {}), is_causal=True)
    decoder = VAEDecoderWrapper()
    sd = torch.load(WEIGHTS / "Wan2.1_VAE.pth", map_location="cpu")
    decoder.load_state_dict({k: v for k, v in sd.items() if "decoder." in k or "conv2" in k})
    decoder.to(device, torch.float16).requires_grad_(False).eval()
    pipe = CausalInferencePipeline(config, generator=generator, vae_decoder=decoder)
    pipe.generator.load_state_dict(load_file(WEIGHTS / "base_distilled_model/base_distill.safetensors"))
    pipe = pipe.to(device=device, dtype=torch.bfloat16)
    pipe.vae_decoder.to(torch.float16)
    vae = get_wanx_vae_wrapper(str(WEIGHTS), torch.float16)
    vae.requires_grad_(False)
    vae.eval()
    return pipe, vae.to(device, torch.bfloat16)


def resizecrop(image, th: int, tw: int):
    w, h = image.size
    if h / w > th / tw:
        nw, nh = w, int(w * th / tw)
    else:
        nh, nw = h, int(h * tw / th)
    left, top = (w - nw) / 2, (h - nh) / 2
    return image.crop((left, top, left + nw, top + nh))


@torch.no_grad()
def run_job(pipe, vae, job: dict, device: torch.device) -> np.ndarray:
    kb = torch.tensor(job["keyboard"], dtype=torch.float32)
    ms = torch.tensor(job["mouse"], dtype=torch.float32)
    n_video = kb.shape[0]
    assert ms.shape[0] == n_video and (n_video - 1) % 4 == 0
    n_lat = (n_video - 1) // 4 + 1
    assert n_lat % BLOCK == 0, f"latent frames {n_lat} must be a multiple of {BLOCK}"
    set_seed(int(job.get("seed", 0)))
    proc = v2.Compose([v2.Resize(size=(H, W), antialias=True), v2.ToTensor(), v2.Normalize([0.5] * 3, [0.5] * 3)])
    image = proc(resizecrop(load_image(job["image"]), H, W))[None, :, None].to(device, torch.bfloat16)
    pad = torch.zeros_like(image).repeat(1, 1, 4 * (n_lat - 1), 1, 1)
    tiler = {"tiled": True, "tile_size": [44, 80], "tile_stride": [23, 38]}
    img_cond = vae.encode(torch.cat([image, pad], dim=2), device=device, **tiler).to(device)
    mask = torch.ones_like(img_cond)
    mask[:, :, 1:] = 0
    cond = {
        "cond_concat": torch.cat([mask[:, :4], img_cond], dim=1).to(device, torch.bfloat16),
        "visual_context": vae.clip.encode_video(image).to(device, torch.bfloat16),
        "mouse_cond": ms[None].to(device, torch.bfloat16),
        "keyboard_cond": kb[None].to(device, torch.bfloat16),
    }
    noise = torch.randn([1, 16, n_lat, 44, 80], device=device, dtype=torch.bfloat16)
    videos = pipe.inference(noise=noise, conditional_dict=cond, return_latents=False, mode="universal", profile=False)
    v = rearrange(torch.cat(videos, dim=1), "B T C H W -> B T H W C")
    return ((v.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)[0]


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
    jobs = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
    pipe, vae = load_models(device)
    for i, job in enumerate(jobs):
        out = Path(job["out"])
        if finished(out, job.get("n_frames", len(job["keyboard"]))):
            log.info("skip %s", out)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = run_job(pipe, vae, job, device)
        temporary = out.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, frames, allow_pickle=False)
        temporary.replace(out.with_suffix(".npy"))
        iio.imwrite(out, frames, fps=25)
        log.info("[%d/%d] %s frames=%d", i + 1, len(jobs), out, len(frames))
    return 0


if __name__ == "__main__":
    sys.exit(main())
