"""Procedural seed scenes: 1-3 text boards with known strings composited onto text-free backgrounds."""

import random
from dataclasses import dataclass

from reread.geometry import Intrinsics, Pose
from reread.scene import FONTS, Scene, Script, TextInstance, board_from_pixels

WORDS: dict[Script, tuple[str, ...]] = {
    "latin": (
        "BAKERY",
        "PHARMACY",
        "HOTEL",
        "LIBRARY",
        "GARAGE",
        "MARKET",
        "BOOKS",
        "CINEMA",
        "FLOWERS",
        "BARBER",
        "OPEN 24H",
        "EXIT 7B",
        "ROUTE 66",
        "NO PARKING",
        "BANK",
        "POST OFFICE",
        "BUS STOP",
        "DENTIST",
        "LAUNDRY",
        "GALLERY",
        "TAILOR",
        "BUTCHER",
        "MUSEUM",
        "GATE 12",
        "ICE CREAM",
        "TICKETS",
        "HARDWARE",
        "PLATFORM 4",
    ),
    "devanagari": (
        "दुकान",
        "दवाखाना",
        "पुस्तकालय",
        "बाज़ार",
        "होटल",
        "डाकघर",
        "बैंक",
        "मिठाई",
        "चाय",
        "किताबें",
        "सब्ज़ी",
        "अस्पताल",
        "स्टेशन",
        "निकास",
        "भोजनालय",
    ),
    "han": (
        "面包店",
        "药房",
        "书店",
        "超市",
        "旅馆",
        "银行",
        "邮局",
        "餐厅",
        "医院",
        "车站",
        "出口",
        "茶馆",
        "花店",
        "理发店",
        "咖啡",
    ),
    "arabic": (
        "مخبز",
        "صيدلية",
        "مكتبة",
        "سوق",
        "فندق",
        "بنك",
        "مطعم",
        "مستشفى",
        "محطة",
        "مخرج",
        "مقهى",
        "بريد",
        "زهور",
        "حلاق",
        "متحف",
    ),
}
# Pronounceable non-words: a lexical prior cannot "autocorrect" these into the right answer.
NONWORDS: tuple[str, ...] = (
    "BLORVENT",
    "KAPRUZE",
    "MIDNOLT",
    "TRESKAV",
    "QUOLBIN",
    "ZANDREK",
    "FEMLOR",
    "GRIMBOLT",
    "VESKARO",
    "PLONDRIX",
    "SKARVEL",
    "DUNTREP",
    "MORLASK",
    "BRENQUIL",
    "TOVRANE",
)

PALETTES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((250, 245, 230), (20, 20, 20)),
    ((25, 60, 120), (250, 250, 250)),
    ((160, 20, 30), (255, 240, 210)),
    ((20, 90, 50), (250, 250, 240)),
    ((250, 200, 40), (15, 15, 15)),
)


@dataclass(frozen=True)
class SeedSpec:
    n_signs: int
    scripts: tuple[Script, ...]
    nonword: bool


def make_scene(scene_id: str, rng: random.Random, spec: SeedSpec, intr: Intrinsics, background: str | None) -> Scene:
    """Primary board centred and facing the camera; optional side boards angled toward the centre."""
    start = Pose(y=-1.6)
    layouts = [((320.0, 130.0), 4.5, 0.0), ((110.0, 190.0), 5.5, 35.0), ((540.0, 185.0), 5.5, -35.0)]
    insts = []
    for k in range(spec.n_signs):
        script = spec.scripts[k % len(spec.scripts)]
        if script == "latin" and spec.nonword and k == 0:
            text, misspelled = rng.choice(NONWORDS), True
        else:
            text, misspelled = rng.choice(WORDS[script]), False
        (cx, cy), depth, yaw = layouts[k]
        cx += rng.uniform(-30, 30)
        cy += rng.uniform(-15, 15)
        width = (2.2 if k == 0 else 1.5) * rng.uniform(0.85, 1.15)
        aspect = max(2.0, min(5.0, 0.9 * len(text))) if script == "latin" else 2.6
        board, ink = rng.choice(PALETTES)
        insts.append(
            TextInstance(
                id=f"{scene_id}_t{k}",
                text=text,
                script=script,
                font=rng.choice(FONTS[script]),
                corners=board_from_pixels((cx, cy), depth * rng.uniform(0.9, 1.1), width, aspect, yaw, start, intr),
                board_rgb=board,
                text_rgb=ink,
                misspelled=misspelled,
            )
        )
    return Scene(scene_id, intr, start, tuple(insts), background, {"spec": spec.__dict__})


def pilot_specs(n: int, seed: int = 0) -> list[SeedSpec]:
    """Stratified pilot mix: mostly Latin single signs, some multi-sign, non-words and non-Latin scripts."""
    rng = random.Random(seed)
    base = [
        SeedSpec(1, ("latin",), False),
        SeedSpec(1, ("latin",), True),
        SeedSpec(2, ("latin", "devanagari"), False),
        SeedSpec(2, ("latin", "han"), False),
        SeedSpec(3, ("latin", "arabic", "latin"), True),
    ]
    return [base[i % len(base)] if i < len(base) * 2 else rng.choice(base) for i in range(n)]
