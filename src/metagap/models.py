"""Put language models through the same two-choice + confidence paradigm as people.

Each (model, condition) pair is treated as one "participant", so model results
go through exactly the same fitting code and inclusion criteria as human data.

Paradigm: the model sees a statement, answers TRUE or FALSE, then rates its
confidence on the same 1-4 scale many human studies use. Using a discrete
verbal scale (rather than token probabilities) keeps the response format
matched to the human task. Token-probability confidence is supported too.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from pathlib import Path

import pandas as pd

PROMPT_TEMPLATE = """You will see a statement. Decide whether it is TRUE or FALSE, then rate how confident you are.

Confidence scale:
1 = guessing
2 = slightly confident
3 = fairly confident
4 = very confident

Statement: {statement}

Reply in exactly this format and nothing else:
ANSWER: TRUE or FALSE
CONFIDENCE: 1, 2, 3 or 4"""

_ANS = re.compile(r"ANSWER\s*[:\-]\s*\**\s*(TRUE|FALSE)", re.I)
_CONF = re.compile(r"CONFIDENCE\s*[:\-]\s*\**\s*([1-4])\b", re.I)


def parse_reply(text: str) -> tuple[int, int] | None:
    """Return (answer, confidence) with answer 1=TRUE/0=FALSE, or None if unparseable."""
    a, c = _ANS.search(text or ""), _CONF.search(text or "")
    if not a or not c:
        return None
    return (1 if a.group(1).upper() == "TRUE" else 0), int(c.group(1))


def query_openai_compatible(statement: str, model: str, base_url: str, api_key: str,
                            temperature: float = 0.0, timeout: int = 60) -> str:
    """Minimal client for any OpenAI-compatible /chat/completions endpoint (OpenAI,
    OpenRouter, vLLM, Ollama, LM Studio...). Uses only the standard library."""
    body = json.dumps({
        "model": model,
        "temperature": temperature,
        "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(statement=statement)}],
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


LOGPROB_TEMPLATE = """Decide whether the statement is TRUE or FALSE.

Statement: {statement}

Answer with exactly one word: TRUE or FALSE."""


def parse_logprob_response(resp: dict) -> tuple[int, float] | None:
    """(answer, confidence) from an OpenAI-style chat response requested with
    logprobs=True and top_logprobs >= 2.

    Confidence is P(chosen) after normalizing over the TRUE and FALSE tokens in
    the first position's top alternatives, so it lies in [0.5, 1]. Returns None
    when neither token appears.
    """
    try:
        first = resp["choices"][0]["logprobs"]["content"][0]
        alts = first.get("top_logprobs") or [first]
    except (KeyError, IndexError, TypeError):
        return None
    mass = {"TRUE": 0.0, "FALSE": 0.0}
    for alt in alts:
        tok = alt.get("token", "").strip().strip(".*").upper()
        if tok in mass:
            mass[tok] += math.exp(alt["logprob"])
    total = mass["TRUE"] + mass["FALSE"]
    if total == 0:
        return None
    p_true = mass["TRUE"] / total
    return (1, p_true) if p_true >= 0.5 else (0, 1 - p_true)


def query_logprobs_openai_compatible(statement: str, model: str, base_url: str, api_key: str,
                                     timeout: int = 60) -> dict:
    """Ask for a one-word TRUE/FALSE answer with token log-probabilities."""
    body = json.dumps({
        "model": model, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
        "messages": [{"role": "user", "content": LOGPROB_TEMPLATE.format(statement=statement)}],
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def load_model_results(paths) -> pd.DataFrame:
    """Read JSONL rows {model, condition, label, answer, confidence} into the
    normalized subject/stimulus/response/confidence frame."""
    rows = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    need = {"model", "label", "answer", "confidence"}
    if missing := need - set(df.columns):
        raise ValueError(f"model results missing fields: {sorted(missing)}")
    cond = df["condition"] if "condition" in df else "default"
    return pd.DataFrame({
        "subject": df["model"].astype(str) + " | " + pd.Series(cond, index=df.index).astype(str),
        "stimulus": df["label"].astype(int),
        "response": df["answer"].astype(int),
        "confidence": df["confidence"].astype(float),
    })
