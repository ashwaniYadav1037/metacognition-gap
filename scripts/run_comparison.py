"""Fit humans and models with identical code, then compare.

    python scripts/run_comparison.py --humans path/to/confidence_database \
        --models results/models/*.jsonl --out results/

Writes human_fits.csv, model_fits.csv, dataset_summary.csv, model_percentiles.csv
and comparison.png to --out.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metagap import (  # noqa: E402
    FitCriteria,
    comparison_figure,
    fit_directory,
    fit_subjects,
    human_percentiles,
    load_model_results,
    summary,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--humans", required=True, help="folder with Confidence Database data_*.csv files")
    ap.add_argument("--models", nargs="+", required=True, help="model result JSONL files")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-trials", type=int, default=100)
    ap.add_argument("--title-note", default="")
    a = ap.parse_args()

    crit = FitCriteria(min_trials=a.min_trials)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    human = fit_directory(a.humans, crit)
    if human.empty:
        raise SystemExit("no usable human datasets found")
    models = fit_subjects(load_model_results(a.models), dataset="models", crit=crit)

    human.to_csv(out / "human_fits.csv", index=False)
    models.to_csv(out / "model_fits.csv", index=False)
    summary(human).to_csv(out / "dataset_summary.csv", index=False)

    inc = human["included"].sum()
    print(f"humans: {inc} of {len(human)} participants included across {human['dataset'].nunique()} datasets")
    dropped = models[~models["included"]]
    for _, r in dropped.iterrows():
        print(f"model excluded: {r['subject']} ({r['exclusion_reason']})")
    if models["included"].any():
        pct = human_percentiles(human, models)
        pct.to_csv(out / "model_percentiles.csv", index=False)
        print(pct.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        comparison_figure(human, models, a.title_note).savefig(out / "comparison.png", dpi=150,
                                                                bbox_inches="tight")
        print(f"figure: {out / 'comparison.png'}")


if __name__ == "__main__":
    main()
