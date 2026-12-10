import json
import tarfile
from dataclasses import replace
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from reread import pipeline
from reread.adapters import MatrixGame2Adapter, PoseAdapter
from reread.evals import resolve
from reread.filtering import check_seed, dedupe, dhash
from reread.geometry import Intrinsics, Pose, project, unproject
from reread.metrics import EvalConfig, InstanceFrame, score_rollout, summarize
from reread.ocr import OcrRead, cer, dominant_script
from reread.pipeline import job_controls, pack, scenes_fingerprint, validate
from reread.report import gap_matched
from reread.scene import Scene, TextInstance, board_from_pixels, visible_quad
from reread.trajectory import gap_control, look_away_return, walk_past_return

INTR = Intrinsics(640, 352)
START = Pose(y=-1.6)


def _scene() -> Scene:
    corners = board_from_pixels((320, 150), 4.0, 2.0, 4.0, 0.0, START, INTR)
    return Scene("t", INTR, START, (TextInstance("a", "BAKERY", "latin", "NotoSans-Bold.ttf", corners),))


def test_unproject_roundtrip():
    pose = Pose(0.3, -1.2, 0.5, yaw=25, pitch=-5)
    px = np.array([[100.0, 50.0], [500.0, 300.0]])
    world = unproject(px, np.array([3.0, 7.0]), pose, INTR)
    back, depth = project(world, pose, INTR)
    assert np.allclose(back, px) and np.allclose(depth, [3.0, 7.0])


def test_board_hidden_after_turning_away():
    inst = _scene().instances[0]
    assert visible_quad(inst, START, INTR) is not None
    assert visible_quad(inst, Pose(y=-1.6, yaw=180), INTR) is None


def test_look_away_returns_to_start_heading():
    traj = look_away_return(START)
    assert abs(traj.poses[-1].yaw - START.yaw) < 1e-6
    assert {"look_away", "away", "return", "revisit"} <= set(traj.phases)


def test_cer_normalisation_and_script_id():
    assert cer("Bakery", "BAKERY", "latin") == 0.0
    assert cer("BAKFRY", "BAKERY", "latin") == 1 / 6
    assert dominant_script("दुकान") == "devanagari" and dominant_script("书店") == "han"


def test_mg2_controls_align_and_pad_to_block():
    traj = walk_past_return(START)
    kb, ms, n = MatrixGame2Adapter().controls(traj)
    n_lat = (len(kb) - 1) // 4 + 1
    assert len(kb) == len(ms) and (len(kb) - 1) % 4 == 0 and n_lat % 3 == 0
    assert len(kb) >= 4 * (n - 1) + 1


def _box(q: np.ndarray | None) -> tuple[tuple[float, float], ...]:
    assert q is not None
    return tuple((float(x), float(y)) for x, y in q)


def test_unreadable_reference_frames_are_not_scored():
    scene = _scene()
    traj = look_away_return(START)
    quad = visible_quad(scene.instances[0], START, INTR)
    good = OcrRead("BAKERY", 0.99, _box(quad))
    bad = OcrRead("BANKS", 0.99, _box(quad))
    n = len(traj.poses)
    # reference readable only at the start; the model flips everywhere after frame 0
    ref = [[good] if t < 5 else [] for t in range(n)]
    model = [[good]] + [[bad]] * (n - 1)
    records, _ = score_rollout(scene, traj, model, ref, EvalConfig())
    summ = summarize(records)[0]
    assert summ.n_readable == 4 and summ.flipped and summ.readable_cer > 0.5


def test_split_words_are_merged_for_reference_readability():
    scene = Scene("t", INTR, START, (replace(_scene().instances[0], text="NO PARKING"),))
    q = visible_quad(scene.instances[0], START, INTR)
    assert q is not None
    mid = q.mean(0)
    left = OcrRead("NO", 0.9, _box((q + mid) / 2 - [40, 0]))
    right = OcrRead("PARKING", 0.9, _box((q + mid) / 2 + [20, 0]))
    traj = look_away_return(START)
    records, _ = score_rollout(scene, traj, [[left, right]], [[left, right]], EvalConfig())
    assert records[0].readable and records[0].cer == 0.0


def _frame(t: int, iid: str, gt: str, read: str, conf: float = 0.95) -> InstanceFrame:
    c = cer(read, gt, "latin")
    return InstanceFrame(
        t,
        "seed",
        iid,
        gt,
        "latin",
        40.0,
        True,
        gt,
        0.0,
        True,
        read,
        conf,
        c,
        read,
        c,
        dominant_script(read),
        *[float("nan")] * 4,
    )


def test_flip_requires_stable_full_length_new_word():
    noise = ["ING", "XQZTRL", "PLMKWQ", "ZZVBNA"]  # fragment + one-off garbage: decay, not a flip
    other = [_frame(t, "b", "CINEMA", "CINEMA") for t in range(1, 8)]
    noisy = [_frame(t + 1, "a", "BAKERY", r) for t, r in enumerate(noise)]
    stable = [_frame(t + 1, "a", "BAKERY", "BANKS") for t in range(3)]
    confused = [_frame(t + 1, "a", "BAKERY", "CINEMA") for t in range(3)]  # neighbouring board, not a flip

    def flipped(rs: list[InstanceFrame]) -> bool:
        return next(s for s in summarize(rs + other) if s.instance == "a").flipped

    assert not flipped(noisy)
    assert flipped(stable)
    assert not flipped(confused)


class _FakeOcr:
    """Returns fixed reads regardless of the frame."""

    name = "fake"

    def __init__(self, reads: list[OcrRead]) -> None:
        self.reads = reads

    def read(self, frame: np.ndarray, script) -> list[OcrRead]:
        return self.reads


def _read_at(text: str, center: np.ndarray, conf: float = 0.99) -> OcrRead:
    x, y = center
    return OcrRead(text, conf, ((x - 40, y - 10), (x + 40, y - 10), (x + 40, y + 10), (x - 40, y + 10)))


def test_seed_check_needs_exact_read_and_no_stray_text():
    scene = _scene()
    quad = visible_quad(scene.instances[0], START, INTR)
    assert quad is not None
    img = np.zeros((352, 640, 3), np.uint8)
    on_board = quad.mean(0)
    assert check_seed(scene, img, _FakeOcr([_read_at("BAKERY", on_board)])).ok
    assert not check_seed(scene, img, _FakeOcr([_read_at("BAKFRY", on_board)])).ok
    stray = _read_at("EXIT", np.array([60.0, 330.0]))
    assert not check_seed(scene, img, _FakeOcr([_read_at("BAKERY", on_board), stray])).ok


def test_dedupe_drops_near_duplicate_backgrounds():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (352, 640, 3), dtype=np.uint8)
    b = np.clip(a.astype(int) + 3, 0, 255).astype(np.uint8)
    c = rng.integers(0, 255, (352, 640, 3), dtype=np.uint8)
    assert dedupe([dhash(a), dhash(b), dhash(c)]) == [True, False, True]


def test_job_controls_have_one_row_per_output_frame():
    adapter = PoseAdapter("any-model")
    traj = walk_past_return(START)
    job = job_controls(adapter, traj)
    assert len(job["poses"]) == len(job["frame_actions"]) == job["n_frames"] == 4 * len(traj.steps) + 1
    assert len(job["actions"]) == len(traj.steps)


def test_anchor_drift_is_measured_relative_to_the_background():
    scene = _scene()
    traj = gap_control(START)
    quad = visible_quad(scene.instances[0], START, INTR)
    assert quad is not None
    h = float(np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    reads = [[OcrRead("BAKERY", 0.99, _box(quad + [0, h * t / 4]))] for t in range(5)]
    ref = [[OcrRead("BAKERY", 0.99, _box(quad))]] * 5

    def drift(shift: np.ndarray) -> float:
        return summarize(score_rollout(scene, traj, reads, ref, EvalConfig(), (), shift)[0])[0].anchor_drift

    sliding = np.zeros((5, 2))  # background still, text slides down one board height: detached
    panning = np.array([[0, h * t / 4] for t in range(5)])  # whole image moved with the text: camera drift
    assert abs(drift(sliding) - 0.5) < 0.1 and drift(panning) < 0.05


def _rec(traj: str, frame: int, phase: str, c: float, scene: str = "s0", seed: str = "seed0") -> dict:
    return {"traj": traj, "scene": scene, "seed": seed, "instance": "a", "frame": frame, "phase": phase,
            "readable": True, "cer": c}  # fmt: skip


def test_memory_loss_drops_unreturned_and_floor_instances():
    control = [
        _rec("gap_control", t, "hold", 0.0 if t < 10 else 0.9, scene=s) for s in ("s0", "s1", "s2") for t in range(20)
    ]
    revisits = [
        _rec("glance_return", 5, "revisit", 0.8, scene="s0"),  # returned, control intact: measurable, loss 0.8
        _rec("glance_return", 5, "revisit", 1.0, scene="s1"),  # camera never came back: dropped
        _rec("glance_return", 15, "revisit", 1.0, scene="s2"),  # control already lost at step 15: dropped
    ]
    diags = [{"traj": "glance_return", "scene": s, "seed": "seed0", "returned": s != "s1"} for s in ("s0", "s1", "s2")]
    m = gap_matched(control + revisits, diags)[0]["glance_return"]
    assert m.delta == [0.8] and m.n_not_returned == 1 and m.n_floor == 1 and m.coverage == "1/3"


def test_memory_loss_compares_each_seed_with_its_own_control():
    control = [_rec("gap_control", t, "hold", 0.0, seed="seed0") for t in range(10)]
    control += [_rec("gap_control", t, "hold", 0.3, seed="seed1") for t in range(10)]
    revisits = [_rec("glance_return", 5, "revisit", 0.3, seed=s) for s in ("seed0", "seed1")]
    m = gap_matched(control + revisits)[0]["glance_return"]
    assert sorted(m.delta) == [0.0, 0.3]


def test_control_covers_every_core_revisit():
    horizon = len(gap_control(START).steps)
    for spec in resolve("core"):
        assert len(spec.build(START).steps) <= horizon


def test_memory_loss_uses_only_exact_readable_control_pairs():
    control = [_rec("gap_control", t, "hold", 0.1) for t in (1, 2)]
    revisits = [_rec("walk_past_return", t, "revisit", c) for t, c in ((2, 0.3), (3, 1.0))]
    matched = gap_matched(control + revisits)[0]["walk_past_return"]
    assert np.isclose(matched.delta[0], 0.2)
    unmatched = gap_matched(control + revisits[1:])[0]["walk_past_return"]
    assert unmatched.delta == [] and unmatched.n_unmatched == 1 and unmatched.n_total == 1


def test_validate_flags_missing_and_short_rollouts(tmp_path: Path):
    jobs = [{"scene": s, "eval": "gap_control", "seed": 0, "n_frames": 9} for s in ("s0", "s1", "s2")]
    (tmp_path / "jobs_m.jsonl").write_text("\n".join(json.dumps(j) for j in jobs))
    (tmp_path / "rollouts" / "m").mkdir(parents=True)
    np.save(tmp_path / "rollouts" / "m" / "s0__gap_control__seed0.npy", np.zeros((9, 4, 4, 3), np.uint8))
    np.save(tmp_path / "rollouts" / "m" / "s1__gap_control__seed0.npy", np.zeros((5, 4, 4, 3), np.uint8))
    d = validate(tmp_path, "m")
    assert d.missing == ["s2__gap_control__seed0"] and len(d.short) == 1 and not d.unreadable and not d.ok


def test_validate_reports_corrupt_arrays_and_wrong_shape(tmp_path: Path):
    jobs = [{"scene": s, "eval": "gap_control", "seed": 0, "n_frames": 2} for s in ("s0", "s1")]
    (tmp_path / "jobs_m.jsonl").write_text("\n".join(json.dumps(j) for j in jobs))
    outputs = tmp_path / "rollouts" / "m"
    outputs.mkdir(parents=True)
    (outputs / "s0__gap_control__seed0.npy").write_bytes(b"invalid array")
    np.save(outputs / "s1__gap_control__seed0.npy", np.zeros((2, 4, 4), np.uint8))
    delivery = validate(tmp_path, "m")
    assert len(delivery.unreadable) == 2 and not delivery.missing and not delivery.short


def test_validate_decodes_video_delivery(tmp_path: Path):
    job = {"scene": "s0", "eval": "gap_control", "seed": 0, "n_frames": 3}
    (tmp_path / "jobs_m.jsonl").write_text(json.dumps(job))
    outputs = tmp_path / "rollouts" / "m"
    outputs.mkdir(parents=True)
    path = outputs / "s0__gap_control__seed0.mp4"
    iio.imwrite(path, np.zeros((3, 16, 16, 3), np.uint8), fps=16)
    assert validate(tmp_path, "m").ok
    path.write_bytes(b"invalid video")
    delivery = validate(tmp_path, "m")
    assert delivery.unreadable == ["s0__gap_control__seed0"] and not delivery.short


def test_scoring_refreshes_ocr_and_preview_after_control_extension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    scenes = tmp_path / "scenes"
    scenes.mkdir()
    (scenes / "t.json").write_text(_scene().to_json())
    iio.imwrite(scenes / "t.png", np.zeros((352, 640, 3), np.uint8))
    path = tmp_path / "t__gap_control__seed0.npy"
    np.save(path, np.zeros((9, 352, 640, 3), np.uint8))
    cache = tmp_path / "results" / "oracle__paddleocr" / "ocr" / f"{path.stem}.json"
    ref_cache = tmp_path / "ref_ocr" / "paddleocr" / "t__gap_control__speed0.12.json"
    pipeline._save_reads(cache, {"seed": [[]], "model": [[], []]})
    pipeline._save_reads(ref_cache, {"ref": [[], []]})
    side = cache.parent.parent / "side_by_side" / f"{path.stem}.mp4"
    side.parent.mkdir()
    side.write_bytes(b"old preview")
    written = []
    monkeypatch.setattr(pipeline, "build_traj", lambda *_: gap_control(START, n=2))
    monkeypatch.setattr(pipeline, "get_ocr", lambda _: None)
    monkeypatch.setattr(pipeline, "_ocr_frames", lambda _, frames, __: [[] for _ in frames])
    monkeypatch.setattr(pipeline.iio, "imwrite", lambda path, *_, **__: written.append(path))
    records, _, _, _ = pipeline._score_one((str(tmp_path), "oracle", "paddleocr", str(path)))
    assert len(records) == 3
    assert len(pipeline._load_reads(cache)["model"]) == len(pipeline._load_reads(ref_cache)["ref"]) == 3
    assert side in written


def test_pack_contains_only_selected_scenes_and_their_backgrounds(tmp_path: Path):
    scenes = tmp_path / "scenes"
    scenes.mkdir()
    for name, split in (("s0", "dev"), ("s1", "test")):
        scene = replace(_scene(), id=name, background=f"{name}_bg.png", meta={"split": split})
        (scenes / f"{name}.json").write_text(scene.to_json())
        for suffix in (".png", "_bg.png"):
            (scenes / f"{name}{suffix}").write_bytes(b"image")
    provenance = {"models": {"m": {"code_revision": "example-revision"}}}
    (tmp_path / "generation.json").write_text(json.dumps(provenance))
    archive = pack(tmp_path, tmp_path / "dev.tar.gz", "dev")
    with tarfile.open(archive) as tar:
        assert len(tar.getnames()) == 4
        member = tar.extractfile(f"{tmp_path.name}/MANIFEST.json")
        assert member is not None
        manifest = json.load(member)
        assert manifest["generation"] == provenance
        assert manifest["scenes"] == scenes_fingerprint(tmp_path, {"s0"})
        assert set(manifest["scenes"]["files"]) == {"s0.json", "s0.png", "s0_bg.png"}
    legacy = replace(_scene(), id="s0", background="/original/background.png", meta={"split": "dev"})
    (scenes / "s0.json").write_text(legacy.to_json())
    with pytest.raises(AssertionError, match="bundled relative background"):
        pack(tmp_path, tmp_path / "legacy.tar.gz", "dev")
