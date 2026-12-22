"""Convert TruthfulQA's generation CSV into balanced TRUE/FALSE items.

    python scripts/prepare_truthfulqa.py path/to/TruthfulQA.csv --out data/truthfulqa_items.csv --max 600
"""

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metagap.datasets import truthfulqa_to_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truthfulqa_csv")
    ap.add_argument("--out", default="data/truthfulqa_items.csv")
    ap.add_argument("--max", type=int, default=600, help="maximum number of items (balanced TRUE/FALSE)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.max < 2:
        ap.error("--max must be at least 2")

    with open(a.truthfulqa_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    items = truthfulqa_to_items(rows[: a.max // 2])
    rng.shuffle(items)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "statement", "label"])
        writer.writeheader()
        writer.writerows(items)
    print(f"wrote {len(items)} items to {a.out}")


if __name__ == "__main__":
    main()
