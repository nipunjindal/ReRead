#!/usr/bin/env python3
"""Generate text-free seed backgrounds with FLUX.1-schnell (Apache-2.0). Run in a venv with diffusers.

Usage: python scripts/gen_backgrounds.py FLUX_DIR OUT_DIR N
"""

import logging
import sys
from pathlib import Path

import torch
from diffusers import FluxPipeline

PLACES = (
    "a quiet european street with shop facades",
    "an indoor shopping mall corridor",
    "a train station platform",
    "a narrow alley between brick buildings",
    "a small village square",
    "a suburban road with houses",
    "a warehouse interior",
    "a park path with trees and benches",
    "a modern office lobby",
    "a market street in south asia",
    "a street in an east asian city at dusk",
    "a desert town street with adobe buildings",
    "a parking garage",
    "a harbour promenade",
    "a hospital corridor",
    "a city sidewalk on a rainy day",
    "a mountain village street",
    "a subway station hallway",
    "a school courtyard",
    "a gas station forecourt",
)
# Added for the 200-scene run; backgrounds 0-159 keep their run2 prompts.
MORE_PLACES = (
    "an airport terminal concourse",
    "a covered bazaar with stalls",
    "a quiet residential lane in a japanese town",
    "a hotel corridor with doors",
    "a university library reading room",
    "a riverside walkway under a bridge",
    "a supermarket aisle end with empty shelves",
    "a rooftop terrace in a city",
    "a bus stop on a busy road",
    "a cobblestone old town street",
    "a stairwell in an apartment building",
    "a factory floor",
    "a courtyard of a middle eastern house",
    "a seaside boardwalk",
    "a snowy village street",
    "a museum gallery hall with blank walls",
    "an underground pedestrian tunnel",
    "a loading dock behind shops",
    "a tropical town street with palm trees",
    "a mall food court",
)


def place(i: int) -> str:
    """Prompt place for background `i`; the first 160 match the run2 generation exactly."""
    if i < 160:
        return PLACES[i % len(PLACES)]
    allp = PLACES + MORE_PLACES
    return allp[i % len(allp)]


STYLE = (
    "first-person eye-level photo looking straight ahead, wide angle, plain blank walls, "
    "absolutely no text, no letters, no signs, no logos, no writing, realistic, natural light"
)


log = logging.getLogger("gen_backgrounds")


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    flux_dir, out_dir, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = FluxPipeline.from_pretrained(flux_dir, torch_dtype=torch.bfloat16).to("cuda")
    for i in range(n):
        path = out_dir / f"bg_{i:03d}.png"
        if path.exists():
            continue
        prompt = f"{place(i)}, {STYLE}"
        img = pipe(
            prompt,
            height=576,
            width=1024,
            num_inference_steps=4,
            guidance_scale=0.0,
            generator=torch.Generator("cpu").manual_seed(i),
        ).images[0]
        img.save(path)
        log.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
