"""Generate SYNTHETIC data in the Confidence Database layout so the pipeline can be
exercised end to end without downloading anything. None of this is real data.

    python scripts/make_synthetic.py --out data/synthetic
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from metad_llm import simulate_observer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "humans").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)

    # three fake "studies", 1/2 coding and a 4-point scale like many real datasets
    for study, n_subj in [("SyntheticA_2026", 30), ("SyntheticB_2026", 40), ("SyntheticC_2026", 25)]:
        rows = []
        for s in range(1, n_subj + 1):
            d = rng.uniform(0.8, 2.2)
            noise = rng.gamma(2.0, 0.35)  # spread of metacognitive noise across people
            _, _, tr = simulate_observer(300, d, noise, criterion=rng.normal(0, 0.2), seed=int(rng.integers(1e9)))
            rows.append(pd.DataFrame({
                "Subj_idx": s, "Stimulus": tr["stimulus"] + 1, "Response": tr["response"] + 1,
                "Confidence": tr["rating"], "RT_dec": rng.gamma(4, 0.15, 300).round(3),
                "RT_conf": rng.gamma(3, 0.12, 300).round(3)}))
        pd.concat(rows).to_csv(out / "humans" / f"data_{study}.csv", index=False)

    # two fake "models"
    for name, d, noise in [("synthetic-model-sharp", 1.6, 0.2), ("synthetic-model-blunt", 1.6, 2.0)]:
        _, _, tr = simulate_observer(600, d, noise, seed=int(rng.integers(1e9)))
        with open(out / "models" / f"{name}.jsonl", "w") as f:
            for i in range(len(tr["stimulus"])):
                f.write(json.dumps({"model": name, "condition": "synthetic", "item_id": f"i{i}",
                                    "label": int(tr["stimulus"][i]), "answer": int(tr["response"][i]),
                                    "confidence": int(tr["rating"][i])}) + "\n")
    print(f"synthetic data written to {out}")


if __name__ == "__main__":
    main()
