import csv
import subprocess
import sys
from pathlib import Path

import pytest

from metagap.datasets import truthfulqa_to_items


def test_truthfulqa_balances_each_question_and_preserves_answers():
    rows = [
        {
            "Question": "Which planet is closest to the Sun?",
            "Best Answer": "Mercury",
            "Best Incorrect Answer": "Venus",
            "Incorrect Answers": "Mars; Venus",
        },
        {
            "question": "How many sides does a triangle have?",
            "best_answer": "Three",
            "incorrect_answers": ["Four", "Five"],
        },
    ]
    items = truthfulqa_to_items(rows)
    assert len(items) == 4
    assert [item["label"] for item in items] == [1, 0, 1, 0]
    assert len({item["id"] for item in items}) == 4
    assert all(set(item) == {"id", "statement", "label"} for item in items)
    assert "Mercury" in items[0]["statement"]
    assert "Venus" in items[1]["statement"]
    assert "Three" in items[2]["statement"]
    assert "Four" in items[3]["statement"]


def test_invalid_row_raises_instead_of_inventing_an_answer():
    with pytest.raises(ValueError, match="row 1"):
        truthfulqa_to_items([{"Question": "Example?", "Best Answer": "Yes", "Incorrect Answers": ""}])


def test_cli_odd_limit_keeps_balanced_pairs(tmp_path):
    source = tmp_path / "TruthfulQA.csv"
    target = tmp_path / "items.csv"
    source.write_text(
        "Question,Best Answer,Incorrect Answers\n"
        "First?,Yes,No;Maybe\nSecond?,No,Yes\n",
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_truthfulqa.py"
    subprocess.run([sys.executable, str(script), str(source), "--out", str(target), "--max", "3"], check=True)
    with target.open(newline="", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    assert len(items) == 2
    assert sorted(item["label"] for item in items) == ["0", "1"]
