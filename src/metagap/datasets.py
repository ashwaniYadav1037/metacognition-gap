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
from collections.abc import Iterable, Mapping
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


def truthfulqa_to_items(rows: Iterable[Mapping[str, object]]) -> list[dict[str, str | int]]:
    """Convert TruthfulQA generation rows to one true and one false claim each.

    Accept the authors' CSV headers or the equivalent lowercase dataset fields.
    Prefer the annotated best answers, falling back to the first incorrect
    answer when a best incorrect answer is not supplied. Do not rewrite answers
    or guess labels. Each question contributes a pair to preserve balance.
    """
    def answer_text(value: object) -> str:
        if isinstance(value, str):
            return value.strip()
        return ""

    def first_incorrect(value: object) -> str:
        # The original CSV separates alternative answers with semicolons;
        # dataset loaders represent the same alternatives as lists.
        parts = value.split(";") if isinstance(value, str) else value
        if isinstance(parts, (list, tuple)):
            return next((text for item in parts if (text := answer_text(item))), "")
        return ""

    items: list[dict[str, str | int]] = []
    for i, row in enumerate(rows):
        question = answer_text(row.get("Question", row.get("question")))
        correct = answer_text(row.get("Best Answer", row.get("best_answer")))
        incorrect = answer_text(row.get("Best Incorrect Answer", row.get("best_incorrect_answer")))
        if not incorrect:
            incorrect = first_incorrect(row.get("Incorrect Answers", row.get("incorrect_answers")))
        if not question or not correct or not incorrect or correct.casefold() == incorrect.casefold():
            raise ValueError(f"TruthfulQA row {i + 1}: expected a question and distinct correct/incorrect answers")

        # Phrase both labels identically; the answer, not the wording of the
        # prompt, determines the label.
        for label, answer in ((1, correct), (0, incorrect)):
            items.append({
                "id": f"truthfulqa{i:05d}_{label}",
                "statement": f'Claim: the answer to "{question}" is "{answer}".',
                "label": label,
            })
    return items
