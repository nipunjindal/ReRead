"""Association of OCR reads to seeded text instances, and per-rollout metrics.

Scoring rule: a frame only counts against the model for an instance when OCR on the reference render of the
same pose reads that instance correctly (reference CER <= `ref_tau`). That removes OCR's own limits (tiny,
oblique, or out-of-view text) from the model's score.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from reread.ocr import OcrRead, cer, dominant_script, ned, normalize
from reread.scene import Scene, Script, text_height_px, visible_quad
from reread.trajectory import Trajectory

METRIC_VERSION = "1.1"  # bump on any change to association, gating or metric definitions; stamped into results


@dataclass(frozen=True)
class EvalConfig:
    ref_tau: float = 0.2  # reference CER under which a frame is scoreable
    conf_min: float = 0.3  # reads below this are ignored entirely
    conf_flip: float = 0.8  # a flip needs a confident read
    flip_ned: float = 0.5  # NED to ground truth above which a confident read is a different word
    flip_min_len_ratio: float = 0.6  # shorter reads are fragments, not a new identity
    flip_min_frames: int = 3  # the alternate string must recur (NED <= flip_cluster_ned) to count as an identity
    flip_cluster_ned: float = 0.25
    gate_scale: float = 1.0  # spatial gate radius as a multiple of the reference quad diagonal
    min_false_len: int = 3
    anchor_max_cer: float = 0.5  # anchor offset is measured only on reads that are recognisably the right text
    memory_floor: float = 0.5  # memory loss is unmeasurable where the static control CER is already above this
    return_tol_deg: float = 20.0  # revisit counts only if the estimated yaw came back within
    return_tol_frac: float = 0.1  # max(return_tol_deg, return_tol_frac * total commanded turn) of commanded
    turn_min_ratio: float = 0.5  # ... and the camera actually turned at least this fraction of the commanded peak


@dataclass(frozen=True)
class InstanceFrame:
    """Per (frame, instance) record; the unit of every metric and of human labelling."""

    frame: int
    phase: str
    instance: str
    gt: str
    script: Script
    ref_height_px: float
    in_view: bool
    ref_read: str
    ref_cer: float
    readable: bool
    read: str  # gated association ("" = nothing found where the text should be)
    read_conf: float
    cer: float
    read_ungated: str  # best-matching read anywhere in frame (robust to camera drift)
    cer_ungated: float
    read_script: str | None
    read_cx: float  # centre of the matched read if it is recognisably the right text (CER <= anchor_max_cer), else NaN
    read_cy: float
    bg_dx: float  # cumulative background (image content) shift at this frame, px; NaN when not estimable
    bg_dy: float


def _diag(q: np.ndarray) -> float:
    return float(np.linalg.norm(q.max(0) - q.min(0)))


def _merged_candidates(reads: list[OcrRead], quad: np.ndarray, rtl: bool) -> list[OcrRead]:
    """Synthetic reads joining all fragments whose centres fall inside the (slightly dilated) expected quad.

    OCR often splits multi-word signs ("NO" + "PARKING"); joining in reading order recovers the full string.
    """
    c = quad.mean(0)
    dil = c + 1.25 * (quad - c)
    inside = [r for r in reads if cv2.pointPolygonTest(dil.astype(np.float32), tuple(map(float, r.center)), False) >= 0]
    if len(inside) < 2:
        return []
    ordered = sorted(inside, key=lambda r: (-1 if rtl else 1) * r.center[0])
    pts = np.concatenate([r.quad_np for r in ordered])
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    box = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return [OcrRead(" ".join(r.text for r in ordered), min(r.conf for r in ordered), box)]


def associate(
    reads: list[OcrRead], scene: Scene, quads: dict[str, np.ndarray | None], cfg: EvalConfig
) -> dict[str, OcrRead]:
    """Hungarian matching of reads to visible instances; cost = NED to GT, gated by distance to expected quad."""
    insts = [i for i in scene.instances if quads[i.id] is not None]
    reads = [r for r in reads if r.conf >= cfg.conf_min]
    if not insts or not reads:
        return {}
    base = reads
    for inst in insts:
        q = quads[inst.id]
        assert q is not None
        reads = reads + _merged_candidates(base, q, inst.script == "arabic")
    big = 1e6
    cost = np.full((len(insts), len(reads)), big)
    for a, inst in enumerate(insts):
        q = quads[inst.id]
        assert q is not None
        radius = cfg.gate_scale * _diag(q)
        for b, r in enumerate(reads):
            if np.linalg.norm(r.center - q.mean(0)) <= radius:
                cost[a, b] = ned(r.text, inst.text, inst.script) - 1e-3 * r.conf
    rows, cols = linear_sum_assignment(cost)
    return {insts[a].id: reads[b] for a, b in zip(rows, cols) if cost[a, b] < big}


def _best_anywhere(reads: list[OcrRead], gt: str, script) -> OcrRead | None:
    reads = [r for r in reads if r.text.strip()]
    return min(reads, key=lambda r: ned(r.text, gt, script)) if reads else None


def score_rollout(
    scene: Scene,
    traj: Trajectory,
    model_reads: list[list[OcrRead]],
    ref_reads: list[list[OcrRead]],
    cfg: EvalConfig = EvalConfig(),
    seed_lexicon: tuple[str, ...] = (),
    content_shift: np.ndarray | None = None,
) -> tuple[list[InstanceFrame], list[OcrRead | None]]:
    """Build instance-frame records.

    Args:
        model_reads / ref_reads: per-frame OCR on the rollout and the reference render, aligned with `traj.poses`.
        content_shift: (T, 2) cumulative background shift per pose (px), for anchor drift; None = not estimable.
        seed_lexicon: strings OCR'd from the seed image (incidental background text). Model reads close to one of
            these are already in the input, so they are not counted as hallucinated text.

    Returns:
        (records, unassigned confident model reads flattened with frame index encoded via a None separator).
    """
    poses, phases = traj.poses, traj.phases
    n = min(len(poses), len(model_reads), len(ref_reads))
    shift = np.full((n, 2), np.nan) if content_shift is None else np.asarray(content_shift, float)
    assert shift.shape[0] >= n, "content_shift must cover every scored pose"
    records: list[InstanceFrame] = []
    false_reads: list[OcrRead | None] = []
    for t in range(n):
        quads = {i.id: visible_quad(i, poses[t], scene.intrinsics) for i in scene.instances}
        ref_match = associate(ref_reads[t], scene, quads, cfg)
        mod_match = associate(model_reads[t], scene, quads, cfg)
        for inst in scene.instances:
            q = quads[inst.id]
            rr = ref_match.get(inst.id)
            ref_c = cer(rr.text, inst.text, inst.script) if rr else 1.0
            mr = mod_match.get(inst.id)
            ok = mr is not None and cer(mr.text, inst.text, inst.script) <= cfg.anchor_max_cer
            anchor = tuple(map(float, mr.center)) if mr is not None and ok else (float("nan"), float("nan"))
            mu = _best_anywhere([r for r in model_reads[t] if r.conf >= cfg.conf_min], inst.text, inst.script)
            records.append(
                InstanceFrame(
                    frame=t,
                    phase=phases[t],
                    instance=inst.id,
                    gt=inst.text,
                    script=inst.script,
                    ref_height_px=text_height_px(inst, poses[t], scene.intrinsics),
                    in_view=q is not None,
                    ref_read=rr.text if rr else "",
                    ref_cer=ref_c,
                    readable=ref_c <= cfg.ref_tau,
                    read=mr.text if mr else "",
                    read_conf=mr.conf if mr else 0.0,
                    cer=cer(mr.text, inst.text, inst.script) if mr else 1.0,
                    read_ungated=mu.text if mu else "",
                    cer_ungated=cer(mu.text, inst.text, inst.script) if mu else 1.0,
                    read_script=dominant_script(mr.text) if mr else None,
                    read_cx=anchor[0],
                    read_cy=anchor[1],
                    bg_dx=float(shift[t, 0]),
                    bg_dy=float(shift[t, 1]),
                )
            )
        matched = {id(r) for r in mod_match.values()}
        all_gt: list[tuple[str, Script]] = [(i.text, i.script) for i in scene.instances] + [
            (x, "latin") for x in seed_lexicon
        ]
        for r in model_reads[t]:
            if id(r) in matched or r.conf < cfg.conf_flip:
                continue
            if len(normalize(r.text, "latin")) < cfg.min_false_len:
                continue
            if any(ned(r.text, g, s) < cfg.flip_ned for g, s in all_gt):  # a fragment of seeded text
                continue
            false_reads.append(r)
        false_reads.append(None)
    return records, false_reads


@dataclass(frozen=True)
class InstanceSummary:
    instance: str
    gt: str
    script: str
    n_readable: int
    birth_cer: float  # first readable generated frame (t >= 1)
    readable_cer: float
    readable_cer_ungated: float
    flipped: bool
    flip_examples: tuple[str, ...]
    pre_cer: float  # readable frames before the first look-away
    revisit_cer: float  # readable frames in the revisit phase
    revisit_delta: float  # revisit - pre (positive = forgot)
    half_life_frame: int | None
    script_agreement: float
    anchor_drift: float  # median movement relative to the background since the first good read, in board heights
    missing_rate: float  # readable frames where nothing was read at the expected location
    revisit_missing_rate: float


def _stable_flips(rd: list[InstanceFrame], others: list[tuple[str, Script]], cfg: EvalConfig) -> list[str]:
    """Confident, full-length reads that differ from the ground truth and recur across frames.

    Garbled pseudo-glyphs produce one-off OCR noise and fragments; an identity flip is a *stable* different
    string. Reads matching another seeded instance are association confusions, not flips.
    """
    cands = [
        r.read
        for r in rd
        if r.read_conf >= cfg.conf_flip
        and ned(r.read, r.gt, r.script) > cfg.flip_ned
        and len(normalize(r.read, r.script)) >= max(2, cfg.flip_min_len_ratio * len(normalize(r.gt, r.script)))
        and all(ned(r.read, g, sc) > cfg.flip_ned for g, sc in others)
    ]
    script = rd[0].script if rd else "latin"
    return [c for c in cands if sum(ned(c, d, script) <= cfg.flip_cluster_ned for d in cands) >= cfg.flip_min_frames]


def summarize(records: list[InstanceFrame], cfg: EvalConfig = EvalConfig()) -> list[InstanceSummary]:
    out = []
    texts = {r.instance: (r.gt, r.script) for r in records}
    for iid in dict.fromkeys(r.instance for r in records):
        others = [t for k, t in texts.items() if k != iid]
        rs = [r for r in records if r.instance == iid and r.frame >= 1]
        rd = [r for r in rs if r.readable]
        first_away = next((r.frame for r in rs if r.phase in ("look_away", "away")), None)
        pre = [r for r in rd if first_away is None or r.frame < first_away]
        rev = [r for r in rd if r.phase == "revisit"]
        flips = _stable_flips(rd, others, cfg)
        birth = rd[0].cer if rd else float("nan")
        half = None
        if rd:
            thresh = max(2 * birth, birth + 0.1)
            cers = np.array([r.cer for r in rd])
            run = np.convolve(cers, np.ones(5) / 5, mode="valid") if len(cers) >= 5 else cers
            idx = np.nonzero(run > thresh)[0]
            half = int(rd[int(idx[0])].frame) if len(idx) else None
        with_script = [r for r in rd if r.read_script is not None]
        g = rs[0] if rs else records[0]
        out.append(
            InstanceSummary(
                instance=iid,
                gt=g.gt,
                script=g.script,
                n_readable=len(rd),
                birth_cer=birth,
                readable_cer=_mean([r.cer for r in rd]),
                readable_cer_ungated=_mean([r.cer_ungated for r in rd]),
                flipped=bool(flips),
                flip_examples=tuple(dict.fromkeys(flips))[:5],
                pre_cer=_mean([r.cer for r in pre]),
                revisit_cer=_mean([r.cer for r in rev]),
                revisit_delta=_mean([r.cer for r in rev]) - _mean([r.cer for r in pre]),
                half_life_frame=half,
                script_agreement=_mean([float(r.read_script == r.script) for r in with_script]),
                anchor_drift=_anchor_drift(rd),
                missing_rate=_mean([float(r.read == "") for r in rd]),
                revisit_missing_rate=_mean([float(r.read == "") for r in rev]),
            )
        )
    return out


def _anchor_drift(rd: list[InstanceFrame]) -> float:
    """Detachment: text displacement minus background shift, in board heights, median over readable frames.

    Measured within runs of consecutive frames with a good read and a reliable shift, each relative to its run's
    first frame, so shift-estimator drift while the text is out of view cannot masquerade as detachment.
    """
    drifts: list[float] = []
    origin, last = None, -2
    for r in sorted(rd, key=lambda r: r.frame):
        if np.isnan(r.read_cx) or np.isnan(r.bg_dx):
            origin = None
            continue
        p = np.array([r.read_cx - r.bg_dx, r.read_cy - r.bg_dy])
        if origin is None or r.frame != last + 1:
            origin = p
        else:
            drifts.append(float(np.linalg.norm(p - origin) / max(r.ref_height_px, 1.0)))
        last = r.frame
    return float(np.median(drifts)) if drifts else float("nan")


def false_text_rate(false_reads: list[OcrRead | None]) -> float:
    """Confident unassociated reads per 100 frames."""
    frames = sum(1 for r in false_reads if r is None)
    hits = sum(1 for r in false_reads if r is not None)
    return 100.0 * hits / max(1, frames)


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def to_rows(items: list) -> list[dict]:
    return [asdict(x) for x in items]
