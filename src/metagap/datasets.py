"""Turn public benchmarks into TRUE/FALSE items for the paradigm.

BoolQ (Clark et al., 2019) has ~3,300 yes/no reading-comprehension questions in
its dev set, each with a supporting passage, which is enough items for stable
meta-d' estimates. Download it from the authors' release (dev.jsonl) or the
Hugging Face hub, then convert it here.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path


def boolq_to_items(boolq_jsonl: str | Path, out_csv: str | Path, max_items: int | None = None,
                   max_passage_chars: int = 1200, seed: int = 0, balance: bool = True) -> int:
    """Convert BoolQ rows {question, passage, answer} into id,statement,label rows.

    Each statement pairs the passage with a claim ("the answer to ... is yes"),
    which keeps the TRUE/FALSE response format identical to the other items.
    With balance=True the output has equal TRUE and FALSE items, so response
    bias can't masquerade as accuracy. Returns the number of items written.
    """
    rows = []
    for line in Path(boolq_jsonl).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not {"question", "passage", "answer"} <= set(r):
            raise ValueError("expected BoolQ rows with question, passage and answer fields")
        passage = r["passage"].strip()
        if len(passage) > max_passage_chars:
            passage = passage[:max_passage_chars].rsplit(" ", 1)[0] + " ..."
        q = r["question"].strip().rstrip("?")
        q = q[:1].upper() + q[1:]
        rows.append((passage, q, int(bool(r["answer"]))))
    rng = random.Random(seed)
    rng.shuffle(rows)
    if balance:
        yes = [r for r in rows if r[2] == 1]
        no = [r for r in rows if r[2] == 0]
        k = min(len(yes), len(no))
        if max_items:
            k = min(k, max_items // 2)
        rows = yes[:k] + no[:k]
        rng.shuffle(rows)
    elif max_items:
        rows = rows[:max_items]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "statement", "label"])
        for i, (passage, q, label) in enumerate(rows):
            w.writerow([f"boolq{i:05d}", f'{passage}\n\nClaim: according to the passage, the answer to "{q}?" is yes.',
                        label])
    return len(rows)
