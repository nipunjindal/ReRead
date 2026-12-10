"""`reread` command line.

reread list                                   # the eval suite and what each eval measures
reread filter  --bg DIR                       # judge backgrounds (text-free, sharp, exposed, unique)
reread seeds   --run RUN [--bg DIR] --n 20    # filtered backgrounds -> verified seed scenes
reread jobs    --run RUN --model NAME         # action scripts for your model -> RUN/jobs_NAME.jsonl
reread oracle  --run RUN                      # noise-floor rollouts (a perfect world model)
reread validate --run RUN --model NAME        # check rollouts against the job file before scoring
reread score   --run RUN --model NAME         # OCR + metrics -> RUN/results/NAME__paddleocr
reread report  --run RUN --model NAME         # markdown report with bootstrap CIs
reread compare --run RUN [--split dev|test]   # leaderboard across every scored model (scene-clustered CIs)
reread pack    --run RUN --out F.tar.gz [--split dev]  # shareable scene set with checksums and versions
reread smoke   --run DIR                      # end-to-end self-test on synthetic scenes (no GPU needed)
"""

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path

from reread import pipeline
from reread.evals import EVALS, SUITE_METRICS
from reread.filtering import FilterConfig
from reread.ocr import OCR_ENGINES, get_ocr
from reread.report import compare, load, write_report

log = logging.getLogger("reread")


def cmd_list(_: argparse.Namespace) -> None:
    for e in EVALS.values():
        print(f"{e.name}  [{e.suite}, {e.camera} camera, {e.steps()} steps]")
        for label, text in (("policy", e.policy), ("measures", e.measures)):
            print(textwrap.fill(text, 110, initial_indent=f"  {label:<9}", subsequent_indent=" " * 11))
        print(f"  {'catches':<9}{', '.join(e.failure_modes)}")
        print(f"  {'metrics':<9}{', '.join(e.metrics)}\n")
    print("Metrics (every eval):")
    for k, v in SUITE_METRICS.items():
        print(textwrap.fill(v, 110, initial_indent=f"  {k}: ", subsequent_indent="    "))


def cmd_filter(a: argparse.Namespace) -> None:
    bg = Path(a.bg)
    paths = sorted(p for p in bg.iterdir() if p.suffix.lower() in pipeline.IMAGE_EXTS)
    rows = pipeline.filter_backgrounds(paths, get_ocr(a.ocr), FilterConfig())
    out = Path(a.out) if a.out else bg / "filter.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} backgrounds pass -> {out}")


def cmd_smoke(a: argparse.Namespace) -> None:
    """Synthetic seeds -> oracle -> score -> report; the oracle must read back near-perfectly."""
    run = Path(a.run)
    written = pipeline.make_seeds(run, None, a.n, a.ocr)
    assert written == a.n, f"only {written}/{a.n} seeds passed; see {run / 'filter' / 'seeds.jsonl'}"
    pipeline.write_oracle(run, "glance_return")
    res = pipeline.score(run, "oracle", a.ocr, a.workers)
    write_report(res)
    rows = load(res / "summary.jsonl")
    worst = {
        sc: max(r["readable_cer"] for r in rows if r["script"] == sc) for sc in sorted({r["script"] for r in rows})
    }
    print(f"smoke: {len(rows)} instances, oracle readable CER max per script {worst} (report: {res / 'report.md'})")
    if a.n >= 5:
        assert set(worst) == {"latin", "devanagari", "han", "arabic"}, f"scripts not covered: {sorted(worst)}"
    assert all(v <= 0.1 for v in worst.values()), "oracle should be read back almost perfectly; check the OCR install"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="reread", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, *, run: bool = True, model: bool = False, ocr: bool = False, evals: bool = False):
        p = sub.add_parser(name)
        if run:
            p.add_argument("--run", required=True, help="run directory")
        if model:
            p.add_argument("--model", required=True, help="matrix-game-2 | sana-wm | oracle | any name")
        if ocr:
            p.add_argument("--ocr", default="paddleocr", choices=OCR_ENGINES)
        if evals:
            p.add_argument("--evals", default="core", help="core | extended | all | comma-separated names")
        return p

    add("list", run=False)
    p = add("filter", run=False, ocr=True)
    p.add_argument("--bg", required=True)
    p.add_argument("--out")
    p = add("seeds", ocr=True)
    p.add_argument("--bg", help="background image dir (default: synthetic backgrounds)")
    p.add_argument("--n", type=int, default=20)
    p = add("jobs", model=True, evals=True)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--extra-seed-scenes", type=int, help="generate seeds >= 1 only for the first N scenes")
    add("oracle", evals=True)
    for name in ("score", "smoke"):
        p = add(name, model=name == "score", ocr=True)
        p.add_argument("--workers", type=int, default=8)
        if name == "smoke":
            p.add_argument("--n", type=int, default=5)  # first 5 pilot specs cover all four scripts
    add("validate", model=True)
    p = add("pack")
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=("dev", "test"), help="only this split (release dev, hold out test)")
    add("report", model=True, ocr=True)
    p = add("compare")
    p.add_argument("--split", choices=("dev", "test"), help="restrict the leaderboard to one scene split")

    a = ap.parse_args()
    match a.cmd:
        case "list":
            cmd_list(a)
        case "filter":
            cmd_filter(a)
        case "seeds":
            pipeline.make_seeds(Path(a.run), Path(a.bg) if a.bg else None, a.n, a.ocr)
        case "jobs":
            pipeline.write_jobs(Path(a.run), a.model, a.evals, a.seeds, a.extra_seed_scenes)
        case "oracle":
            pipeline.write_oracle(Path(a.run), a.evals)
        case "validate":
            d = pipeline.validate(Path(a.run), a.model)
            print("\n".join(d.problems()) or f"ok: {d.n_expected} rollouts match the job file")
            return 0 if d.ok else 1
        case "pack":
            pipeline.pack(Path(a.run), Path(a.out), a.split)
        case "score":
            write_report(pipeline.score(Path(a.run), a.model, a.ocr, a.workers))
        case "report":
            print(write_report(Path(a.run) / "results" / f"{a.model}__{a.ocr}"))
        case "compare":
            print(compare(Path(a.run), a.split))
        case "smoke":
            cmd_smoke(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
