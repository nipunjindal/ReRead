"""Aggregate scored results into a markdown report with bootstrap CIs, plus a CER-over-time plot."""

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reread.metrics import EvalConfig


def load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def boot(xs: list[float], n: int = 2000, seed: int = 0) -> str:
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return "n/a"
    rng = np.random.default_rng(seed)
    a = np.asarray(xs)
    means = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"{a.mean():.3f} [{lo:.3f}, {hi:.3f}] (n={len(a)})"


def cluster_ci(xs: Sequence[float], groups: Sequence[str], n: int = 2000, seed: int = 0) -> list[float] | None:
    """95% bootstrap CI of the mean, resampling whole groups (scenes): instances in one scene are not independent.

    Args:
        xs: per-instance values (NaNs dropped).
        groups: scene id of each value.

    Returns:
        [lo, hi], or None when fewer than two scenes have a value.
    """
    assert len(xs) == len(groups)
    by: dict[str, list[float]] = defaultdict(list)
    for x, g in zip(xs, groups):
        if not math.isnan(x):
            by[g].append(x)
    if len(by) < 2:
        return None
    sums = np.array([sum(v) for v in by.values()])
    counts = np.array([len(v) for v in by.values()])
    idx = np.random.default_rng(seed).integers(0, len(by), (n, len(by)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def half_life(cers: list[float], level: float = 0.5, window: int = 5) -> float:
    """First step at which the trailing-mean CER exceeds `level`; inf if it never does."""
    for t in range(len(cers)):
        if np.mean(cers[max(0, t - window + 1) : t + 1]) > level:
            return float(t)
    return math.inf


@dataclass(frozen=True)
class MemoryLoss:
    """Per-eval memory loss over the instances where it is measurable."""

    control: list[float]  # gap-control CER at the revisit steps, per kept instance
    delta: list[float]  # revisit CER - control, per kept instance (positive = forgot beyond decay)
    n_total: int  # instances with readable revisit frames
    n_not_returned: int  # dropped: the camera did not turn away and come back (action following failed)
    n_floor: int  # dropped: the static control had already lost the text, so there is nothing left to forget
    gated: bool  # False when the eval's camera path does not allow a return check (translation)
    scenes: list[str]  # scene of each kept instance (parallel to `delta`), for scene-clustered CIs
    n_unmatched: int  # dropped: no readable control frame at the exact revisit step

    @property
    def coverage(self) -> str:
        return f"{len(self.delta)}/{self.n_total}" + ("" if self.gated else ", ungated")


def gap_matched(
    recs: list[dict], diags: Sequence[dict] = (), cfg: EvalConfig | None = None
) -> tuple[dict[str, MemoryLoss], list[float]]:
    """Revisit CER minus the static gap-control CER of the same instance at the same steps (R2M-style).

    Two gates keep the number about memory: rollouts whose camera did not return (`returned` in diagnostics)
    are dropped, and so are instances whose control CER at those steps exceeds `cfg.memory_floor`.

    Returns:
        ({eval: MemoryLoss}, gap-control half-lives per instance).
    """
    cfg = cfg or EvalConfig()
    # Keyed by generation seed too: a revisit is compared with the static control rolled out from the same seed.
    gap: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    for r in recs:
        if r["traj"] == "gap_control" and r["readable"]:
            gap[(r["scene"], r["seed"], r["instance"])][r["frame"]] = r["cer"]
    returned = {(d["traj"], d["scene"], d["seed"]): d.get("returned") for d in diags}
    revisit: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in recs:
        if r["phase"] == "revisit" and r["readable"] and r["traj"] != "gap_control":
            revisit[(r["traj"], r["scene"], r["seed"], r["instance"])].append(r)
    acc: dict[str, dict] = defaultdict(
        lambda: {"control": [], "delta": [], "n": 0, "ret": 0, "floor": 0, "gated": False, "scenes": [], "unmatched": 0}
    )
    for (ev, sc, seed, inst), rs in revisit.items():
        a = acc[ev]
        a["n"] += 1
        a["gated"] |= returned.get((ev, sc, seed)) is not None
        if returned.get((ev, sc, seed)) is False:
            a["ret"] += 1
            continue
        g = gap.get((sc, seed, inst), {})
        paired = [r for r in rs if r["frame"] in g]
        if not paired:
            a["unmatched"] += 1
            continue
        c = float(np.mean([g[r["frame"]] for r in paired]))
        if c > cfg.memory_floor:
            a["floor"] += 1
            continue
        a["control"].append(c)
        a["delta"].append(float(np.mean([r["cer"] for r in paired])) - c)
        a["scenes"].append(sc)
    out = {
        ev: MemoryLoss(a["control"], a["delta"], a["n"], a["ret"], a["floor"], a["gated"], a["scenes"], a["unmatched"])
        for ev, a in acc.items()
    }
    return out, [half_life([g[f] for f in sorted(g)]) for g in gap.values()]


def gap_matched_section(recs: list[dict], diags: list[dict]) -> list[str]:
    by_eval, hl = gap_matched(recs, diags)
    if not hl:
        return []
    rows = [
        [ev, boot(m.control), boot(m.delta), m.coverage, str(m.n_not_returned), str(m.n_floor), str(m.n_unmatched)]
        for ev, m in sorted(by_eval.items())
    ]
    finite = [h for h in hl if math.isfinite(h)]
    cfg = EvalConfig()
    return [
        "## Memory loss: revisit vs gap-matched static control",
        "",
        table(
            rows,
            [
                "eval",
                "control CER at revisit steps",
                "memory loss (revisit CER - control)",
                "measurable",
                "dropped: no return",
                "dropped: control already lost",
                "dropped: no matched control",
            ],
        ),
        "",
        (
            f"Measurable = the camera turned away and came back (yaw error at the revisit <= max("
            f"{cfg.return_tol_deg:g} deg, {cfg.return_tol_frac:g} x total turn), peak >= {cfg.turn_min_ratio:g} of "
            f"commanded) and the static control still had the text (CER <= {cfg.memory_floor:g}). Translation evals "
            "are ungated: parallax makes the image-based yaw estimate unreliable, so their memory loss also "
            "includes action-following error. Memory loss over few measurable instances is not meaningful."
            " Only exact-step readable pairs count; unmatched frames are excluded from both means."
        ),
        "",
        (
            f"Static-camera text half-life (step where 5-step mean CER > 0.5): median over all instances "
            f"{_steps(float(np.median(hl)))}; {len(hl) - len(finite)}/{len(hl)} do not cross within the observed window; "
            "median among those "
            f"that decay {_steps(float(np.median(finite)) if finite else math.inf)}."
        ),
        "",
    ]


def oracle_false_text(res: Path) -> dict[tuple[str, str], float]:
    """Per (scene, eval) false-text rate of the oracle scored with the same OCR: the floor for hallucination."""
    ocr = res.name.split("__")[-1]
    return {
        (r["scene"], r["traj"]): r["false_text_per100"]
        for r in load(res.parent / f"oracle__{ocr}" / "false_text.jsonl")
    }


def net_false_text(rows: list[dict], floor: dict[tuple[str, str], float]) -> list[float]:
    return [r["false_text_per100"] - floor[(r["scene"], r["traj"])] for r in rows if (r["scene"], r["traj"]) in floor]


def _mean(xs: list[float]) -> str:
    xs = [x for x in xs if not math.isnan(x)]
    return f"{np.mean(xs):.2f}" if xs else "n/a"


def _num(xs: list[float]) -> float | None:
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.mean(xs)) if xs else None


def _keep(rows: list[dict], scenes: set[str] | None, seed: str | None) -> list[dict]:
    return [r for r in rows if (scenes is None or r["scene"] in scenes) and (seed is None or r["seed"] == seed)]


def _stat(xs: list[float], groups: list[str]) -> dict:
    return {"mean": _num(xs), "ci95": cluster_ci(xs, groups)}


def headline(res: Path, scenes: set[str] | None = None, seed: str | None = "seed0", write: bool = True) -> dict:
    """Machine-readable leaderboard row for one results directory (also written to `res/headline.json`).

    Args:
        res: results directory (`RUN/results/<model>__<ocr>`).
        scenes: restrict to these scene ids (a split); None = all scored scenes.
        seed: generation seed to report ("seed0" keeps every model on the same footing; extra seeds are for
            variance only); None pools all seeds.
        write: write `headline.json` (only for the default, unfiltered view).

    Returns:
        dict of headline metrics; `ci95` entries are scene-clustered 95% bootstrap intervals.
    """
    summ, recs, diags = (
        _keep(load(res / f), scenes, seed) for f in ("summary.jsonl", "records.jsonl", "diagnostics.jsonl")
    )
    meta = json.loads((res / "meta.json").read_text()) if (res / "meta.json").exists() else {}
    by_eval, hl = gap_matched(recs, diags)
    median_hl = float(np.median(hl)) if hl else math.nan
    ft = oracle_false_text(res)
    ft_rows = [r for r in _keep(load(res / "false_text.jsonl"), scenes, seed) if (r["scene"], r["traj"]) in ft]
    static = [s for s in summ if s["traj"] == "gap_control"]
    flips = [s for s in summ if s["n_readable"]]
    non_latin = [s for s in summ if s["script"] != "latin"]
    row = {
        "name": res.name,
        "model": meta.get("model", res.name),
        "metric_version": meta.get("metric_version", "unversioned"),
        "n_scenes": len({s["scene"] for s in summ}),
        "static_cer": _num([s["readable_cer"] for s in static]),
        "static_cer_ci95": cluster_ci([s["readable_cer"] for s in static], [s["scene"] for s in static]),
        "half_life_steps": None if math.isnan(median_hl) else "never" if math.isinf(median_hl) else median_hl,
        "memory_loss": {
            ev: {
                **_stat(m.delta, m.scenes),
                "measurable": len(m.delta),
                "n": m.n_total,
                "gated": m.gated,
                "n_unmatched": m.n_unmatched,
            }
            for ev, m in by_eval.items()
        },
        "flip_rate": _num([float(s["flipped"]) for s in flips]),
        "flip_rate_ci95": cluster_ci([float(s["flipped"]) for s in flips], [s["scene"] for s in flips]),
        "false_text_net_per_100f": _num(net_false_text(ft_rows, ft)) if ft else None,
        "anchor_drift_static": _num([s.get("anchor_drift", math.nan) for s in static]),
        "script_agreement_non_latin": _num([s["script_agreement"] for s in non_latin]),
        "missing_rollouts": len(meta.get("missing_rollouts", [])),
    }
    if write:
        (res / "headline.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def _steps(x: float) -> str:
    return "never" if math.isinf(x) else f"{x:.0f} steps"


def _fmt(x: float | str | None, ci: list[float] | None = None) -> str:
    if x is None or isinstance(x, str):
        return "n/a" if x is None else x
    return f"{x:.2f}" + (f" ±{(ci[1] - ci[0]) / 2:.2f}" if ci else "")


def _loss(h: dict, ev: str) -> str:
    m = h["memory_loss"].get(ev)
    if m is None:
        return "n/a"
    return f"{_fmt(m['mean'], m.get('ci95'))} ({m['measurable']}/{m['n']}{'' if m['gated'] else ', ungated'})"


def scene_splits(run: Path) -> dict[str, str]:
    """Scene id -> split ("dev" | "test"); scenes made before splits existed count as "dev"."""
    return {
        p.stem: json.loads(p.read_text()).get("meta", {}).get("split", "dev")
        for p in sorted((run / "scenes").glob("*.json"))
    }


def compare(run: Path, split: str | None = None) -> str:
    """One headline row per scored model in `run/results`; writes `leaderboard[_<split>].{md,json}`.

    Args:
        run: run directory.
        split: "dev" | "test" to restrict to that scene split; None = all scenes.
    """
    header = [
        "model",
        "static CER",
        "half-life (steps)",
        "memory loss: glance",
        "look_away",
        "walk_past",
        "flip rate",
        "false text /100f (net of oracle)",
        "anchor drift, static (board heights)",
        "non-Latin script agreement",
        "metric version",
    ]
    scenes = {k for k, v in scene_splits(run).items() if v == split} if split else None
    assert scenes is None or scenes, f"no scenes in split {split!r}"
    dirs = sorted(p for p in (run / "results").iterdir() if (p / "summary.jsonl").exists())
    heads = [headline(r, scenes, write=split is None) for r in dirs]
    versions = {h["metric_version"] for h in heads}
    rows = [
        [
            h["name"] + (f" ({h['missing_rollouts']} missing)" if h["missing_rollouts"] else ""),
            _fmt(h["static_cer"], h["static_cer_ci95"]),
            _fmt(h["half_life_steps"])
            if not isinstance(h["half_life_steps"], float)
            else f"{h['half_life_steps']:.0f}",
            _loss(h, "glance_return"),
            _loss(h, "look_away_return"),
            _loss(h, "walk_past_return"),
            _fmt(h["flip_rate"], h["flip_rate_ci95"]),
            _fmt(h["false_text_net_per_100f"]) if h["false_text_net_per_100f"] is not None else "n/a (score oracle)",
            _fmt(h["anchor_drift_static"]),
            _fmt(h["script_agreement_non_latin"]),
            h["metric_version"],
        ]
        for h in heads
    ]
    n_sc = max((h["n_scenes"] for h in heads), default=0)
    md = "\n".join(
        [
            f"# ReRead leaderboard ({split or 'all'} split, {n_sc} scenes, generation seed 0)",
            "",
            (
                "± = half-width of a scene-clustered 95% bootstrap CI. "
                "Lower is better except half-life and script agreement. Memory loss = revisit CER minus the "
                "gap-matched static control (0 = no forgetting beyond decay); (k/n) = instances where it is "
                "measurable (camera returned, control still had the text); ungated = translation path, where the "
                "return cannot be verified from the video."
            ),
            "",
            table(rows, header),
            "",
            *(
                [f"**Warning: results use different metric versions {sorted(versions)}; they are not comparable.**", ""]
                if len(versions) > 1
                else []
            ),
            *seed_robustness(dirs, scenes),
        ]
    )
    stem = f"leaderboard_{split}" if split else "leaderboard"
    (run / "results" / f"{stem}.md").write_text(md)
    (run / "results" / f"{stem}.json").write_text(json.dumps(heads, indent=2) + "\n")
    return md


def seed_robustness(dirs: list[Path], scenes: set[str] | None) -> list[str]:
    """Markdown table: headline metrics per generation seed, on the scenes that were rolled out with every seed.

    Seed-to-seed spread on the same scenes is the generation noise a leaderboard gap has to exceed.
    """
    rows = []
    for res in dirs:
        summ = _keep(load(res / "summary.jsonl"), scenes, None)
        by_seed: dict[str, set[str]] = defaultdict(set)
        for s in summ:
            by_seed[s["seed"]].add(s["scene"])
        if len(by_seed) < 2:
            continue
        common = set.intersection(*by_seed.values())
        for seed in sorted(by_seed):
            h = headline(res, common, seed, write=False)
            rows.append(
                [
                    res.name,
                    f"{seed} ({len(common)} scenes)",
                    _fmt(h["static_cer"], h["static_cer_ci95"]),
                    _loss(h, "glance_return"),
                    _loss(h, "look_away_return"),
                    _fmt(h["flip_rate"], h["flip_rate_ci95"]),
                ]
            )
    if not rows:
        return []
    header = ["model", "generation seed", "static CER", "memory loss: glance", "look_away", "flip rate"]
    return ["## Seed robustness", "", table(rows, header), ""]


def _returned(ds: list[dict]) -> str:
    flags = [d.get("returned") for d in ds if d.get("returned") is not None]
    return f"{sum(bool(f) for f in flags)}/{len(flags)}" if flags else "n/a"


def write_report(res: Path) -> str:
    """Write `res/report.md` and `res/cer_over_time.png`; returns the markdown."""
    summ, recs, diags = load(res / "summary.jsonl"), load(res / "records.jsonl"), load(res / "diagnostics.jsonl")
    meta = json.loads((res / "meta.json").read_text()) if (res / "meta.json").exists() else {}
    ft = load(res / "false_text.jsonl")
    floor = oracle_false_text(res)
    lines = [f"# ReRead report: {res.name}", ""]
    if meta:
        lines += [
            f"reread {meta['reread_version']}, metric version {meta['metric_version']}, OCR {meta['ocr_models']}",
            "",
        ]

    by_traj: dict[str, list[dict]] = defaultdict(list)
    for s in summ:
        by_traj[s["traj"]].append(s)
    rows = []
    for t, ss in sorted(by_traj.items()):
        rows.append(
            [
                t,
                boot([s["readable_cer"] for s in ss]),
                boot([s["readable_cer_ungated"] for s in ss]),
                boot([float(s["flipped"]) for s in ss if s["n_readable"]]),
                boot([s["revisit_cer"] for s in ss]),
                boot([s["revisit_missing_rate"] for s in ss]),
                boot([r["false_text_per100"] for r in ft if r["traj"] == t]),
                boot(net_false_text([r for r in ft if r["traj"] == t], floor)) if floor else "n/a",
                boot([s.get("anchor_drift", math.nan) for s in ss]),
            ]
        )
    lines += [
        "## Per eval (instance-level means, 95% bootstrap CI)",
        "",
        table(
            rows,
            [
                "eval",
                "readable CER",
                "readable CER (ungated)",
                "flip rate",
                "revisit CER",
                "revisit missing",
                "false text /100f",
                "false text net of oracle",
                "anchor drift (board heights)",
            ],
        ),
        "",
    ]

    lines += gap_matched_section(recs, diags)

    rows = []
    for t in sorted({d["traj"] for d in diags}):
        ds = [d for d in diags if d["traj"] == t]
        rows.append(
            [
                t,
                boot([abs(d["yaw_final_error"]) for d in ds]),
                boot([d["yaw_peak_ratio"] for d in ds]),
                _returned(ds),
                boot([d["scene_sim_end"] for d in ds]),
                boot([d["ref_scene_sim_end"] for d in ds]),
            ]
        )
    lines += [
        "## Action following and generic scene retention",
        "",
        table(
            rows,
            [
                "eval",
                "|yaw err| at end (deg)",
                "yaw peak ratio",
                "camera returned",
                "scene sim first-vs-last (model)",
                "same (reference)",
            ],
        ),
        "",
    ]

    rows = []
    for sc in sorted({s["script"] for s in summ}):
        ss = [s for s in summ if s["script"] == sc]
        rows.append([sc, boot([s["readable_cer"] for s in ss]), boot([s["script_agreement"] for s in ss])])
    lines += ["## Per script", "", table(rows, ["script", "readable CER", "script agreement"]), ""]

    bins = [(0, 24), (24, 40), (40, 64), (64, 1e9)]
    rows = []
    for lo, hi in bins:
        rs = [r for r in recs if r["readable"] and r["frame"] >= 1 and lo <= r["ref_height_px"] < hi]
        rows.append([f"{lo}-{hi if hi < 1e9 else 'inf'}", boot([r["cer"] for r in rs]), str(len(rs))])
    lines += ["## Readable-frame CER by board height (px)", "", table(rows, ["height", "CER", "frames"]), ""]

    flips = [(s["gt"], f) for s in summ for f in s["flip_examples"]]
    lines += ["## Identity-flip examples (gt -> confident read)", ""]
    lines += [f"- `{g}` -> `{f}`" for g, f in flips[:40]] + [""]

    fig, ax = plt.subplots(figsize=(9, 4))
    for t in sorted({r["traj"] for r in recs}):
        rs = [r for r in recs if r["traj"] == t and r["readable"] and r["frame"] >= 1]
        if not rs:
            continue
        frames = sorted({r["frame"] for r in rs})
        mean = [np.mean([r["cer"] for r in rs if r["frame"] == f]) for f in frames]
        ax.plot(frames, mean, label=t, lw=1.2)
    ax.set_xlabel("step")
    ax.set_ylabel("readable-frame CER")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.set_title("CER where the reference render is readable")
    fig.tight_layout()
    fig.savefig(res / "cer_over_time.png", dpi=120)
    lines += ["![cer](cer_over_time.png)", ""]

    md = "\n".join(lines)
    (res / "report.md").write_text(md)
    return md
