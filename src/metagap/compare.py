"""Place each model inside the human M-ratio distribution."""

from __future__ import annotations

import numpy as np
import pandas as pd


def human_percentiles(human: pd.DataFrame, models: pd.DataFrame, metric: str = "m_ratio") -> pd.DataFrame:
    """For each included model row, the percentile of its metric among included humans."""
    h = human.loc[human["included"], metric].dropna().to_numpy()
    if h.size == 0:
        raise ValueError("no included human participants")
    m = models.loc[models["included"]].copy()
    m["human_percentile"] = [100.0 * (h < v).mean() + 50.0 * (h == v).mean() for v in m[metric]]
    m["human_median"] = float(np.median(h))
    return m[["subject", "accuracy", "d_prime", "meta_d", metric, "human_percentile", "human_median"]]


def summary(human: pd.DataFrame) -> pd.DataFrame:
    inc = human[human["included"]]
    return (inc.groupby("dataset")
               .agg(participants=("subject", "count"), accuracy=("accuracy", "mean"),
                    d_prime=("d_prime", "mean"), meta_d=("meta_d", "mean"),
                    m_ratio_median=("m_ratio", "median"))
               .reset_index())


def comparison_figure(human: pd.DataFrame, models: pd.DataFrame, title_note: str = ""):
    import matplotlib.pyplot as plt

    h = human.loc[human["included"], "m_ratio"].dropna()
    m = models.loc[models["included"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    lo, hi = np.percentile(h, [0.5, 99.5])
    ax.hist(h.clip(lo, hi), bins=40, color="#9aa7b8", alpha=0.85, label=f"humans (n={len(h)})")
    ax.axvline(1.0, color="black", ls=":", lw=1)
    ymax = ax.get_ylim()[1]
    for i, (_, r) in enumerate(m.iterrows()):
        ax.axvline(r["m_ratio"], color=f"C{i}", lw=2)
        ax.text(r["m_ratio"], ymax * (0.92 - 0.08 * i), " " + r["subject"], color=f"C{i}", fontsize=8)
    ax.set_xlabel("M-ratio (meta-d' / d')")
    ax.set_ylabel("participants")
    ax.set_title("Metacognitive efficiency: models vs. human participants" + title_note)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig
