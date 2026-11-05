"""Convert BoolQ into TRUE/FALSE items.

    python scripts/prepare_boolq.py path/to/boolq/dev.jsonl --out data/boolq_items.csv --max 600
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metagap.datasets import boolq_to_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boolq_jsonl")
    ap.add_argument("--out", default="data/boolq_items.csv")
    ap.add_argument("--max", type=int, default=600, help="number of items (balanced TRUE/FALSE)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    n = boolq_to_items(a.boolq_jsonl, a.out, a.max, seed=a.seed)
    print(f"wrote {n} items to {a.out}")


if __name__ == "__main__":
    main()
