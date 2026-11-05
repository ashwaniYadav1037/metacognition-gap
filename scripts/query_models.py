"""Run the TRUE/FALSE + 1-4 confidence paradigm on one model.

Example (any OpenAI-compatible endpoint):

    export API_KEY=...
    python scripts/query_models.py --model gpt-4o-mini \
        --base-url https://api.openai.com/v1 --items data/statements.csv \
        --out results/models/gpt-4o-mini.jsonl

Local models via Ollama:  --base-url http://localhost:11434/v1 --model llama3.1
Items CSV needs columns: id, statement, label (1 = true, 0 = false).
Use at least a few hundred items; the bundled 60 statements are for smoke tests.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metagap.models import (  # noqa: E402
    parse_logprob_response,
    parse_reply,
    query_logprobs_openai_compatible,
    query_openai_compatible,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--items", default="data/statements.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--confidence", choices=["verbal", "logprob"], default="verbal",
                    help="verbal: 1-4 rating like human studies; logprob: token probability of TRUE/FALSE")
    ap.add_argument("--condition", help="label for this run (default: verbal-4pt-t0 or logprob-t0)")
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()
    condition = a.condition or ("verbal-4pt-t0" if a.confidence == "verbal" else "logprob-t0")

    key = os.environ.get("API_KEY", "none")
    items = list(csv.DictReader(open(a.items)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if Path(a.out).exists():  # resume
        done = {json.loads(line)["item_id"] for line in open(a.out) if line.strip()}
    bad = 0
    with open(a.out, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            if a.confidence == "verbal":
                reply = query_openai_compatible(it["statement"], a.model, a.base_url, key, a.temperature)
                parsed = parse_reply(reply)
            else:
                resp = query_logprobs_openai_compatible(it["statement"], a.model, a.base_url, key)
                parsed = parse_logprob_response(resp)
                reply = json.dumps(resp.get("choices", [{}])[0].get("logprobs"))[:2000]
            if parsed is None:
                bad += 1
                continue
            ans, conf = parsed
            f.write(json.dumps({"model": a.model, "condition": condition, "item_id": it["id"],
                                "label": int(it["label"]), "answer": ans, "confidence": conf,
                                "raw": reply}) + "\n")
    print(f"done; {bad} unparseable replies skipped")


if __name__ == "__main__":
    main()
