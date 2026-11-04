"""Load Confidence Database files and fit meta-d' per participant.

The Confidence Database (Rahnev et al., 2020, Nature Human Behaviour; OSF:
https://osf.io/s46pr) stores each study as data_<Name>.csv plus a readme. Most
files share the columns Subj_idx, Stimulus, Response, Confidence (plus reaction
times), but codings differ: stimulus/response may be 1/2 or 0/1, and confidence
scales range from 2-point to continuous. Always skim a dataset's readme before
trusting its numbers; this loader handles the common layout and skips files it
cannot interpret rather than guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from metad_llm import counts_from_trials, fit_meta_d
from metad_llm.core import bin_confidence

DEFAULT_COLUMNS = {
    "subject": "Subj_idx",
    "stimulus": "Stimulus",
    "response": "Response",
    "confidence": "Confidence",
}


class UnsupportedDataset(ValueError):
    """Raised when a file does not fit the two-choice + confidence layout."""


@dataclass
class FitCriteria:
    min_trials: int = 100
    min_accuracy: float = 0.55
    max_accuracy: float = 0.95
    max_ratings: int = 6  # continuous or very fine scales are re-binned to this
    n_ratings_continuous: int = 4


def normalize(df: pd.DataFrame, columns: dict | None = None) -> pd.DataFrame:
    """Return a frame with subject, stimulus (0/1), response (0/1), confidence (raw)."""
    cols = {**DEFAULT_COLUMNS, **(columns or {})}
    missing = [v for v in cols.values() if v not in df.columns]
    if missing:
        raise UnsupportedDataset(f"missing columns: {missing}")
    out = df[[cols["subject"], cols["stimulus"], cols["response"], cols["confidence"]]].copy()
    out.columns = ["subject", "stimulus", "response", "confidence"]
    out = out.dropna()
    for c in ("stimulus", "response", "confidence"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna()
    stim_vals = sorted(out["stimulus"].unique())
    resp_vals = sorted(out["response"].unique())
    if len(stim_vals) != 2 or set(resp_vals) - set(stim_vals):
        raise UnsupportedDataset(
            f"need exactly two stimulus classes matching response codes; got stimulus={stim_vals[:5]}, "
            f"response={resp_vals[:5]}")
    mapping = {stim_vals[0]: 0, stim_vals[1]: 1}
    out["stimulus"] = out["stimulus"].map(mapping).astype(int)
    out["response"] = out["response"].map(mapping).astype(int)
    return out.reset_index(drop=True)


def _ratings_for_subject(conf: pd.Series, crit: FitCriteria) -> tuple[np.ndarray, int]:
    vals = np.sort(conf.unique())
    if len(vals) <= crit.max_ratings and np.allclose(vals, np.round(vals)):
        # discrete scale: rank the levels the subject actually used
        lookup = {v: i + 1 for i, v in enumerate(vals)}
        return conf.map(lookup).to_numpy(int), len(vals)
    ratings, edges = bin_confidence(conf.to_numpy(float), crit.n_ratings_continuous)
    return ratings, len(edges) - 1


def fit_subjects(df: pd.DataFrame, dataset: str = "", crit: FitCriteria | None = None) -> pd.DataFrame:
    """Fit d', meta-d' and M-ratio for every participant that passes inclusion criteria."""
    crit = crit or FitCriteria()
    rows = []
    for subj, g in df.groupby("subject"):
        acc = float((g["stimulus"] == g["response"]).mean())
        reason = None
        if len(g) < crit.min_trials:
            reason = "too few trials"
        elif not crit.min_accuracy <= acc <= crit.max_accuracy:
            reason = "accuracy out of range"
        if reason is None:
            try:
                ratings, k = _ratings_for_subject(g["confidence"], crit)
                if k < 2:
                    raise ValueError("single confidence level")
                fit = fit_meta_d(*counts_from_trials(g["stimulus"], g["response"], ratings, k))
            except (ValueError, UserWarning) as e:
                reason = f"fit failed: {e}"
        row = {"dataset": dataset, "subject": subj, "n_trials": len(g), "accuracy": acc,
               "included": reason is None, "exclusion_reason": reason or ""}
        if reason is None:
            row.update(d_prime=fit.d_prime, meta_d=fit.meta_d, m_ratio=fit.m_ratio, n_ratings=k)
        rows.append(row)
    return pd.DataFrame(rows)


def fit_dataset_file(path: str | Path, crit: FitCriteria | None = None, columns: dict | None = None):
    path = Path(path)
    name = path.stem.removeprefix("data_")
    df = normalize(pd.read_csv(path, low_memory=False), columns)
    return fit_subjects(df, dataset=name, crit=crit)


def fit_directory(folder: str | Path, crit: FitCriteria | None = None, verbose: bool = True) -> pd.DataFrame:
    """Fit every data_*.csv in a folder; unsupported files are reported and skipped."""
    frames, skipped = [], []
    for f in sorted(Path(folder).glob("data_*.csv")):
        try:
            frames.append(fit_dataset_file(f, crit))
        except UnsupportedDataset as e:
            skipped.append((f.name, str(e)))
    if verbose and skipped:
        print(f"skipped {len(skipped)} file(s):")
        for name, why in skipped:
            print(f"  {name}: {why}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
