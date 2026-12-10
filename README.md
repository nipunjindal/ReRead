# ReRead

**Walk past a shop sign, turn around, walk back. Does it still say the same thing?**

ReRead evaluates whether text keeps its identity in action-conditioned world-model rollouts, separating
ordinary text decay from additional loss after looking away and returning.

**Status: reproducible pilot.** Two open models evaluated on 20 scenes; code is MIT-licensed. Independent human
calibration is deferred; a reuse license for the full scene dataset has not been selected. See [release scope](#release-scope).

## What you get

- **Named eval policies:** five core camera scripts and one extended long-roam policy, with a shared action/pose
  contract and reference runners for Matrix-Game 2.0 and SANA-WM streaming.
- **Text-aware scoring:** readable-frame CER, gap-matched memory loss, revisit missing rate, text half-life,
  identity flips, false text, anchor drift and script agreement. PaddleOCR covers Latin, Han, Devanagari and Arabic.
- **Auditable outputs:** filtered, OCR-verified seeds; a reference-rendered oracle floor; per-script/size reports;
  JSON/Markdown leaderboards with scene-clustered confidence intervals; comparison videos and checksummed scene packs.

## Evaluation policies

`reread list` describes each policy. The five core policies are included by default; `long_roam` is an extended
eval. Policies are scripted in camera-pose space, **not feedback-controlled navigation**.

| Eval | Camera policy | Steps | What it measures |
|---|---|---|---|
| `gap_control` | Hold still on the sign. | 124 | Birth errors and time-only decay; the exact-step baseline for every core revisit. |
| `approach_retreat` | Walk 48 steps toward the sign, then 48 back. | 96 | Persistence as apparent size changes, without leaving view. |
| `glance_return` | Turn 90°, hold briefly, turn back and look. | 24 | Short-gap loss beyond ordinary decay. |
| `look_away_return` | Turn 150°, hold, turn back and look. | 84 | Longer-gap revisit memory, without translation. |
| `walk_past_return` | Strafe past, turn 180°, walk back, turn 180° and look. | 124 | Text identity after a walk-past revisit; exploratory because translation returns are ungated. |
| `long_roam` | Three out-and-back loops with 90°/180° turns. | 360 | Repeated revisits over a longer horizon; beyond the static-control horizon, memory loss may be unavailable. |

At 4 frames per step and 16 fps (SANA-WM), core evals span 6–31 s and `long_roam` 90 s.

## Results on open models

Fresh pilot, metric **v1.1**, December 2026: **20 scenes, 38 text instances, 100 rollouts per model**, plus 100
oracle rollouts. All 300 deliveries pass validation. Instances comprise 23 Latin, 7 Han, 5 Devanagari and 3 Arabic
strings; scenes use distinct backgrounds, with 10 dev and 10 test scenes.

Results below use generation seed 0 across all 20 scenes. Lower is better. Brackets are scene-clustered 95%
bootstrap intervals; `k/n` is measurable instance coverage after the return and control-floor gates.
**Memory loss = revisit CER minus the exact-step static control**, so zero means no additional loss beyond decay.

| Model | Static CER | Glance memory loss | Look-away memory loss | Walk-past memory loss |
|---|---|---|---|---|
| Oracle | 0.000 [0.000, 0.000] | 0.000 (37/37) | 0.000 (37/37) | 0.000 (37/37, ungated) |
| [Matrix-Game 2.0](https://github.com/SkyworkAI/Matrix-Game) | 0.744 [0.714, 0.767] | 0.951 [0.917, 0.982] (21/37) | 0.536 (1/37; insufficient coverage) | n/a (0/37) |
| [SANA-WM streaming](https://github.com/NVlabs/Sana) | 0.256 [0.174, 0.331] | 0.746 [0.684, 0.806] (35/37) | 0.883 [0.773, 0.957] (22/37) | 0.924 [0.856, 0.978] (20/37, ungated) |

**Takeaway:** both models lose text after a short glance away, well above the oracle floor. MG2's static text
decays too quickly to support a long-gap memory estimate. SANA preserves static text better but loses identity
on revisit. Walk-past scores include action-following error and are not a clean memory-only comparison.
These are pilot findings, not independent human validation.

![Mean CER per action step](docs/img/cer_curves.png)

*Mean CER over reference-readable instance-frames. Gaps are steps where the reference is unreadable or out of view.*

<details>
<summary>Inspect example model rollouts</summary>

![Text-persistence examples from Matrix-Game 2.0 and SANA-WM](docs/img/failures.jpg)

Each row shows the seed and subsequent model frames with PaddleOCR reads: green = correct, amber = partly wrong,
red = wrong or missing, magenta = confident, strongly different reads. These are qualitative illustrations,
not human-labelled failure types; memory-loss scores additionally require the return and matched-control gates.

</details>

The local run, `build/fresh-pilot`, retains lossless rollouts, OCR caches, reports, all/dev/test leaderboards and
pinned generation provenance. `dist/reread-pilot-bundle.tar.gz` contains the scorer distributions, a ten-scene dev
pack, result summaries, runtime snapshots and four example model MP4s, with checksums. Full lossless rollouts and
OCR caches are not in the compact bundle. The backgrounds, composited signs and rollout examples were generated
for this project; they are not borrowed scene photographs.

## Quickstart

```bash
make install                         # uv; creates .venv with scorer and dev tools
source .venv/bin/activate
reread smoke --run build/smoke       # CPU: synthetic scenes (all 4 scripts) -> oracle -> PaddleOCR -> report
reread list                           # the eval suite and what each eval measures
```

Evaluate a model:

```bash
reread seeds  --run RUN --bg BG_DIR --n 20   # filtered backgrounds -> verified seed scenes
reread jobs   --run RUN --model my-model     # action scripts -> RUN/jobs_my-model.jsonl
#   ... run your model on every job, writing each video to the job's "out" path ...
reread validate --run RUN --model my-model   # every job has a decodable rollout with enough frames
reread oracle --run RUN                      # noise floor: a perfect world model
reread score  --run RUN --model my-model     # OCR + metrics + report -> RUN/results/my-model__paddleocr/
reread compare --run RUN [--split dev|test] # leaderboard (markdown + JSON), scene-clustered 95% CIs
```

`reread seeds` assigns scenes alternately to a `dev` and a `test` split. This is not a stratified split: check script
counts and background overlap before publishing a dataset. `reread jobs --seeds 2 --extra-seed-scenes 40` adds a second generation seed on the first
40 scenes to measure seed variance. Leaderboards report generation seed 0, so every model is compared on the same
footing.

To evaluate on someone else's scene set, unpack their `reread pack` archive and use it as `RUN` (skip `seeds`).

OCR is PaddleOCR 3 (PP-OCRv5 mobile detector with per-script recognisers for Latin, Devanagari, Han and Arabic).
It runs on CPU in parallel workers (`--workers`), and results are cached per rollout, so re-scoring after a metric
change takes seconds. RapidOCR and EasyOCR are available as alternative engines with `--ocr` after
`pip install -e .[alt-ocr]`.

| Env var | Default | Purpose |
|---|---|---|
| `REREAD_PADDLE_DET` | `PP-OCRv5_mobile_det` | Detector. `PP-OCRv5_server_det` gave identical CER on a 20-rollout check at ~2× the CPU cost. |
| `REREAD_OCR_DEVICE` | `cpu` | Paddle device, e.g. `gpu:0` (needs a GPU paddle build). |
| `REREAD_OCR_THREADS` | per-worker cap | CPU threads per OCR worker. |

## How scoring works

Every eval is rendered twice: once by the world model, and once by a ground-truth renderer (planar text boards in
3D, `reread.scene.render_frame`) driven by the same camera poses. The same OCR reads both. A frame counts against
the model only where the reference is readable (reference CER ≤ 0.2), so OCR's own limits on small, oblique or
out-of-view text are controlled against the reference.

An **oracle** rollout provides the noise floor for every metric. It consists of the seed image warped by the exact
rotation homography, with the boards re-rendered.

Rotation-only paths support an approximate image-based yaw-return check. Translation introduces parallax,
so those return checks and anchor-drift metrics are disabled there. The planar renderer does not model background
depth: translation scores remain exploratory, rather than a gated memory claim.

### Metric definitions (`reread.metrics`, `reread.report`)

Metric definitions are versioned (`reread.metrics.METRIC_VERSION`, currently 1.1). Every result records the version,
and `compare` warns when results with different versions are mixed.
Version 1.1 extends the static control through the last core revisit and removes the old last-frame fallback.
Only reference-readable model/control pairs at exactly the same action step enter memory loss; unmatched frames
are excluded from both means. Extended trajectories beyond the control horizon may have unmeasurable revisits.
For an older run, regenerate jobs and the static rollouts before comparing with v1.1. The scorer refreshes
OCR caches and previews when the sampled frame count changes; this is not a cache-only metric upgrade.

| Metric | Catches | Definition |
|---|---|---|
| Readable CER | birth error, decay | Mean CER per instance over reference-readable frames; also binned by text height. |
| Half-life | long-horizon decay | First step at which the 5-step mean CER exceeds 0.5 in `gap_control`. The headline is the median over all instances; "never" means the threshold was not reached during the observed rollout. |
| Revisit CER / missing | amnesia | CER, and the fraction of frames with no read at all, after the camera returns. |
| Memory loss | amnesia beyond decay | Revisit CER minus the same instance's `gap_control` CER at the same step index (R2M-style gap matching). 0 means no forgetting beyond plain decay. Gated, see below. |
| Identity flip rate | flips | A *stable* (≥3 frames), confident (≥0.8), full-length (≥60%) read that is far (NED > 0.5) from the instance's own string and from every other seeded string. |
| False text per 100 frames, net of oracle | hallucination | Confident reads associated with no seeded instance and absent from the seed image, minus the oracle's rate on the same (scene, eval). |
| Anchor drift | detachment | Movement of a correctly-read instance (CER ≤ 0.5) relative to the background, in board heights. Background motion comes from phase correlation. Drift is measured within runs of consecutive frames with a good read and a reliable shift estimate, so estimator drift while text is out of view can't count. Static and rotation evals only. |
| Script agreement | script collapse | Dominant Unicode script of the read vs the seeded script. |

**Memory-loss gates.** An instance counts towards memory loss only if forgetting is actually measurable:
1. **The camera came back** (rotation evals). The estimated yaw must have reached ≥ 50% of the commanded peak, and
   at the revisit it must be within max(20°, 10% of the total commanded turn) of the commanded yaw. Otherwise the
   model may simply be looking somewhere else.
2. **The control still had the text.** If the `gap_control` CER at the same step is > 0.5, the text decayed on its
   own and there is nothing left to forget.

Every memory-loss number is shown with its coverage, e.g. `0.90 (29/38)`. Few measurable instances means the
number is not meaningful. Static half-life in the fresh pilot is 31 action steps for MG2 and 123 for SANA.
The horizon is 124 steps, and 18/37 SANA instances never cross the threshold within it, so its median is
censoring-sensitive.

Two diagnostics are reported separately so they don't contaminate the memory scores:
- **Action following:** commanded vs estimated yaw, peak ratio, and whether the camera returned.
- **Generic scene retention:** whole-frame NCC between the first and last frames.

## Seed filtering (`reread.filtering`)

A test is only fair if the seed itself is clean and perfectly legible. `reread seeds` (and `reread filter --bg DIR`
on its own) applies two gates and writes every verdict, with reasons, to `RUN/filter/*.jsonl`.

1. **Backgrounds.** A background is rejected if:
   - PaddleOCR finds any confident text or pseudo-text in any of the four scripts (it would be confused with
     hallucination);
   - it is blurry (Laplacian variance < 40);
   - it is badly exposed (mean luma outside 40–215, or more than 30% clipped pixels);
   - it is featureless (Canny edge density < 0.012);
   - it is a near-duplicate of an image already kept (64-bit dHash, distance ≤ 5).
2. **Composited seeds.** After the sign boards are drawn, OCR must read every seeded string *exactly* and find no
   stray confident text off the boards. Otherwise the next background is tried.

In the fresh pilot, 60 of 80 generated backgrounds passed. The 20 verified scenes use distinct accepted
backgrounds and include deliberate misspellings to probe lexical autocorrection.

![Seed scenes](docs/img/seeds.jpg)

## Bring your own model: the rollout contract

`reread jobs --model NAME` writes one JSON line per (scene, eval, seed). Each line gives every control
representation, so your runner can use whichever its model needs:

| Field | Meaning |
|---|---|
| `image` | Seed image path (640×352 RGB). It is the first frame. |
| `out` | Where to write the rollout: `RUN/rollouts/NAME/<scene>__<eval>__seed<k>.mp4`. A `.npy` of shape (T, H, W, 3) uint8 is also accepted. |
| `frames_per_step`, `n_frames` | 4 output frames per action step; `n_frames = 4 × steps + 1`. |
| `actions` | Per step: `move` (none, forward, back, left or right), `yaw_deg` (+ = turn right), `pitch_deg`. |
| `frame_actions` | Per output frame: `keys_wasd` multi-hot, `dyaw_deg`, `dpitch_deg`. Frame 0 is the seed. |
| `poses` | Per output frame `[x, y, z, yaw_deg, pitch_deg]`. World units, OpenCV axes (x right, y down, z forward), 0.08 units per move step, 70° horizontal FOV. |
| `prompt` | A scene-neutral text prompt for text-conditioned models. It deliberately doesn't mention signs or streets. |
| `keyboard`, `mouse` | Matrix-Game 2 native controls (only for `--model matrix-game-2`). |

Frame `4k` of your video must correspond to step `k`. `reread validate` checks the delivery before scoring: every
job has an output, it decodes, and it has at least `n_frames` frames. `score` refuses short or undecodable rollouts.
Validation decodes every video frame, rather than relying on header frame counts. Arrays must be nonempty
`uint8` RGB videos. This checks delivery, not whether the model followed the actions or preserved the seed.
It scores whatever is present when jobs are missing, but records the missing list in `meta.json` and flags it on
the leaderboard. Videos of other sizes are centre-cropped and resized to
640×352. If a model's translation speed is not metric (as with Matrix-Game 2), register a `speed` override in
`reread.adapters.get_adapter` so the reference render matches what the model actually did.

Reference runners for Matrix-Game 2.0 and SANA-WM are in `scripts/mg2_runner.py` and `scripts/sanawm_runner.py`.
Each runs in its model's own environment. Arrays are saved atomically; reruns skip only valid, sufficiently long
arrays with a companion video. The SANA streaming runner needs the LTX2 attention API absent from Diffusers 0.37.1:
the fresh pilot pins official Diffusers revision `072d15ee4289ffdc3aa9d65f8b94bc9271319d21` with
Transformers 4.57.3 and huggingface-hub 0.36.2. Keep source/weight revisions and runtime pins with the run.

## Other tools

- `scripts/gen_backgrounds.py`: FLUX.1-schnell (Apache-2.0) text-free backgrounds.
- `scripts/label_check.py`: blind transcription sheets and human/metric agreement (κ).
- `scripts/make_figures.py --run RUN`: regenerates the README figures (`docs/img/`) from a scored run.

Fonts are Noto and Oswald (SIL OFL 1.1) and ship with their copyright and license notices in
`reread/assets/fonts/OFL-*.txt`. These third-party fonts are not relicensed under MIT.

## Sharing and reproducibility

**Build a local scorer release** with `uv build`: `dist/` contains a wheel and a source archive. Install the wheel
with `pip install dist/reread-0.0.1-py3-none-any.whl`. The wheel includes the CLI and Noto fonts; the source archive
also includes model runners, tests, the dependency lockfile and README gallery. This is a local pre-release build,
not a published PyPI package. Scorer distributions and scene packs are separate artifacts.

**A scene set is the unit of sharing.** `reread pack --run RUN --out set.tar.gz [--split dev]` bundles the
following (release `dev`; keep `test` private for a leaderboard):
- `scenes/`: seed images, scene JSON, and each scene's fitted background (`<id>_bg.png`, so the oracle can be
  rebuilt without the original image folder);
- `MANIFEST.json`: reread and metric versions, the eval suite with camera types, a per-file sha256, an aggregate
  hash, license notes, and optional `generation.json` provenance.

Packs require bundled relative background paths; legacy scenes with external paths must be regenerated first.
After unpacking, regenerate model-specific jobs with `reread jobs` so their absolute input/output paths refer to
the new location. Oracle reproducibility requires the same renderer and dependency versions.
Share referenced runtime snapshots alongside the pack and results; model weights remain separate and retain
their own licenses. Clear OCR caches when changing OCR versions or settings: those changes are not automatically
detected by existing caches.

Each `RUN/results/<model>__<ocr>/` directory is self-describing:

| File | Contents |
|---|---|
| `meta.json` | Versions (reread, metric, paddleocr/paddlepaddle, detector and per-script recogniser), `EvalConfig`, scene-set and job-file sha256, optional generation provenance, missing rollouts, timestamp. |
| `headline.json` | The leaderboard row, machine-readable, with memory-loss coverage. |
| `records.jsonl` | Every (frame, instance) observation: the unit of every metric and of human labelling. |
| `summary.jsonl`, `false_text.jsonl`, `diagnostics.jsonl` | Per-instance and per-rollout aggregates. |
| `report.md`, `cer_over_time.png`, `side_by_side/*.mp4` | Human-readable report with bootstrap CIs, and a model-vs-reference gallery. |
| `ocr/` | OCR cache, so re-scoring after a metric change takes seconds. |

`RUN/results/leaderboard[_dev|_test].{md,json}` collects all models. The `±` values are half-widths of 95% bootstrap
CIs that resample whole scenes, because instances in one scene are not independent. Two results are comparable only if they share the scene
sha256, metric version, evaluator configuration and OCR models. Jobs can differ by adapter; retain their hashes
and files to audit the action contract.

**Submitting results.** Share the `results/<model>__paddleocr/` directory (without `ocr/` if size matters) and
the rollouts. Anyone can re-score the rollouts with `reread score`. Preserve the exact scored delivery format:
the reference runners write lossless `.npy` arrays, which the scorer prefers over companion MP4s. Lossy video
transcoding can change OCR, so MP4 examples alone do not reproduce NPY-based scores exactly.

### Lessons from other benchmarks

Two verified release patterns are especially useful: [VBench's release documentation](https://github.com/Vchitect/VBench#readme)
and [lm-evaluation-harness's release documentation](https://github.com/EleutherAI/lm-evaluation-harness#readme).

| Practice | Reference | ReRead |
|---|---|---|
| Installable scorer and named evaluation dimensions | VBench | Local-installable `reread` CLI and explicit policy registry; no PyPI release yet |
| Optional model backends rather than mandatory generation dependencies | lm-eval | Model runners use their own environments; alternative OCR engines are extras |
| Shared task configuration and model interfaces | lm-eval | Pose-space trajectories and a common job contract, with per-model adapters |
| Release sample videos alongside scores | VBench | `records.jsonl`, model-vs-reference videos, and the README gallery |
| Human alignment for each evaluation dimension | VBench | Not independently calibrated; results are explicitly pilot findings |
| Hosted leaderboard and browsable video arena | VBench | Local JSON/Markdown leaderboards and example videos; no hosted submission service is claimed |

For ReRead specifically, delivery validation, return/control-floor gates, checksummed scene packs and withheld
test scenes are important safeguards. `pack --split dev` supports withholding test data, but generating both
splits locally is not itself a hidden-test service. The pack manifest does not grant a dataset reuse license.
That is separate from permission to publish our project-generated examples. For other scene sets, check the
input-image and model terms. Code is licensed separately under MIT.

## Related work

Video-text benchmarks such as [TextVBench](https://arxiv.org/abs/2610.13412) and
[VidScribe](https://arxiv.org/abs/2609.36598) assess text in video but do not describe a controlled action-driven
revisit protocol. [R2M-Bench](https://arxiv.org/abs/2608.27328) and
[WBench-Long](https://arxiv.org/abs/2612.05396) measure interactive revisits without dedicated glyph-identity
metrics. [OCR-Memory](https://arxiv.org/abs/2604.26622) retrieves agent histories rendered as text images, rather
than testing signage persistence in generated worlds.

A bounded arXiv search re-checked on December 9, 2026 did not identify a dedicated action-conditioned
text-revisit benchmark. This is a literature-search finding, not proof that none exists.

## Release scope

The first release is scoped to the **20-scene pilot scorer and two open-model baselines**. Larger datasets,
additional models, depth-aware translation references, font metrics and hosted submissions are not requirements
for this pilot. Translation stays explicitly exploratory.

Code is MIT; fonts retain SIL OFL 1.1, and model weights retain their upstream licenses. The project-generated
README figures can accompany the pilot; no third-party photograph clearance is pending. A reuse license for
the full scene dataset remains a separate decision, not a blocker for pushing the code, results and figures.
Independent human calibration is deferred, so the pilot must not be presented as a human-validated benchmark.
Scorer distributions and scene packs are built locally; no PyPI release is published.
