# ReRead

Benchmark for text persistence in action-conditioned interactive world models: does a sign still say the same
thing after you approach it, look away, and come back? Built on a uv/ruff/ty template.

## Quick Reference

```bash
make install        # Create venv + install deps (including dev)
make test           # Run pytest
make lint           # Format + lint + type-check (ruff, shfmt, toml-sort, ty)
make type-check     # ty check only
make pre-commit-run # Run all pre-commit hooks
make clean          # Remove .venv and caches
```

Benchmark CLI (`reread`, entry point `reread.cli:main`; see README.md):

```bash
make smoke                                       # end-to-end self-test on synthetic scenes (CPU)
reread list                                      # eval suite: policies + what each measures (reread.evals)
reread filter --bg DIR                           # background filter verdicts (reread.filtering)
reread seeds  --run RUN --bg DIR --n 20          # filtered backgrounds -> verified seeds; RUN/filter/*.jsonl
reread jobs   --run RUN --model M                # universal job file (actions, per-frame poses/keys, prompt)
reread oracle --run RUN                          # noise-floor rollouts
reread validate --run RUN --model M              # rollouts vs job file (missing / short / undecodable)
reread score  --run RUN --model M [--workers 16] # PaddleOCR (cached in results/M__paddleocr/ocr; reference OCR
                                                 # shared across models in RUN/ref_ocr/) + report.md
reread compare --run RUN                         # leaderboard.md across scored models
reread pack --run RUN --out set.tar.gz --split dev # portable scene set + checksums; withhold test scenes
python scripts/label_check.py sheets|agree --out RUN --model M   # blind human transcription vs metric
```

## Project Layout

- `src/reread/` — geometry, scene (reference renderer), trajectory, evals (suite registry), seeds, filtering,
  ocr, metrics, adapters, diagnostics, pipeline (seeds/jobs/oracle/score), report, cli
- `src/reread/assets/fonts/` — OFL Noto fonts, shipped as package data
- `tests/` — Pytest test files
- `scripts/` — label check, FLUX background generation, model runners
  (`mg2_runner.py`, `sanawm_runner.py` run inside each model's own venv, not the reread venv)

## Dependency notes

- OCR default is PaddleOCR 3 (`paddlepaddle` pinned `<3.3`: 3.3's oneDNN path crashes on PP-OCRv5 and is ~20x
  slower with oneDNN off). Paddle resets the root log level on import; `reread.ocr._paddle_model` restores it.
  Default detector is `PP-OCRv5_mobile_det` (same CER as server_det at ~half the CPU); override with
  `REREAD_PADDLE_DET`. `score()` caps OMP/MKL threads per worker, otherwise Paddle oversubscribes all cores.
- `easyocr`/`rapidocr`/`torch` live in the `alt-ocr` extra. Their `opencv-python-headless` would overwrite PaddleX's
  `opencv-contrib-python` (same `cv2` dir), so `[tool.uv] override-dependencies` excludes it.
- SANA-WM streaming requires the gated LTX2 attention API absent from Diffusers 0.37.1. The fresh pilot pins
  official Diffusers revision `072d15ee4289ffdc3aa9d65f8b94bc9271319d21`, compatible with Transformers 4.57.3.
  Record model source/weight revisions and runtime pins in the run's `generation.json`.

## Metric and sharing notes

- Bump `METRIC_VERSION` in `reread/metrics.py` whenever a metric definition or `EvalConfig` default changes;
  `compare` warns on mixed versions. Re-scoring from the OCR cache takes ~15 s per model.
- `EvalSpec.camera` (static | rotation | translation) decides which image-based checks are valid: the yaw return
  gate and anchor drift run only on static/rotation evals (parallax breaks them under translation).
- The oracle video is stepped (each pose held `frames_per_step` frames), so image-shift estimates are skipped for it.
- Scenes store their fitted background as `scenes/<id>_bg.png` (relative path) so `reread pack` archives are
  self-contained; older runs with absolute `background` paths still load but cannot be packed.
- Delivery validation decodes all video frames, reports corrupt arrays, and checks frame counts against jobs.
  Result metadata includes scene-set and job-file hashes and optional `generation.json` provenance; regenerate
  jobs after relocating a packed run.
- Scene `meta.split` is "dev" | "test" (alternating by index); headline/leaderboard use generation seed 0 only and
  scene-clustered CIs (`report.cluster_ci`). Gap-matched memory loss pairs each revisit with the static control
  of the same scene *and* seed at exactly the same step. The static control lasts 124 steps to cover all core
  revisits; unmatched frames are excluded from both means. Extended evals may exceed this horizon.
- Score refreshes OCR caches and previews when the sampled frame count changes. Regenerate jobs and static
  rollouts when upgrading the old 108-step control to metric v1.1.
- Big runs: the streaming SANA pilot peaks near 49 GiB allocated and can fit with MG2 on an 80 GB A100. Check
  free memory before co-locating; both models may slow down, unlike the earlier SANA setup. Both runners save
  arrays atomically and skip only valid, sufficiently long arrays with a companion video, so shards can be restarted.

## Tooling

- **Package manager**: uv (not pip/poetry)
- **Linter/formatter**: ruff (line-length 120, target py310)
- **Type checker**: ty
- **Tests**: pytest (testpaths=tests, pythonpath=src)
- **Pre-commit**: ruff-format, ruff lint, shfmt, toml-sort
- Keep the ruff and toml-sort dev pins in `pyproject.toml` aligned with `.pre-commit-config.yaml`.

## Agent Team

Agent definitions live in `.claude/agents/` (orchestrator, implementer, reviewer). When asked to "pick up issue(s)" or "start polling for issues", follow the orchestrator workflow directly in the main conversation — do not spawn it as a sub-agent.

## Conventions

- Run `make lint` before committing — pre-commit hooks enforce this
- All source goes under `src/reread/`; tests mirror the source structure in `tests/`
- Python >=3.10 required
- Keep this file updated as the project evolves — new deps, conventions, or structural changes should be reflected here

## Coding Standards

- Functional core, imperative shell — FP patterns internally, straightforward public APIs
- Code duplication is often better than the wrong abstraction
- Errors-as-types / errors-as-return-values over try-except; nested try-except is prohibited
- Composition over inheritance
- Early returns and sensible defaults over if-else
- Prefer match-case over if-elif-else
- Liberal use of asserts to affirm expected state
- Global import statements only
- Modern Python 3.10+ type annotations (`list[int]` not `List[int]`)
- Prefer Literals over string enumerations
- Products are `@dataclass` (preferably frozen), sums are `|`, eliminate with `match`
- Protocols and ABCs for decoupling and type lambdas
- Docstrings with argument types, return types, and exceptions; include tensor shapes if applicable
- Liberal logging for observability; never use f-strings in log calls — use structured logging or logger formatting
- Be judicious with comments — skip the obvious, preserve the complex
