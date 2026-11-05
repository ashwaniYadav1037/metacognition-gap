import json

import numpy as np
import pandas as pd
import pytest
from metad_llm import simulate_observer

from metagap import (
    FitCriteria,
    UnsupportedDataset,
    fit_dataset_file,
    fit_subjects,
    human_percentiles,
    load_model_results,
    normalize,
    parse_reply,
)


def _write_confdb(path, n_subj=6, noise=0.5, coding=(1, 2), trials=300, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for s in range(n_subj):
        _, _, tr = simulate_observer(trials, 1.5, noise, seed=int(rng.integers(1e9)))
        frames.append(pd.DataFrame({
            "Subj_idx": s,
            "Stimulus": np.where(tr["stimulus"] == 1, coding[1], coding[0]),
            "Response": np.where(tr["response"] == 1, coding[1], coding[0]),
            "Confidence": tr["rating"], "RT_dec": 0.5,
        }))
    pd.concat(frames).to_csv(path, index=False)


def test_normalize_maps_codes_to_01(tmp_path):
    f = tmp_path / "data_Test_2020.csv"
    _write_confdb(f, coding=(1, 2))
    df = normalize(pd.read_csv(f))
    assert set(df["stimulus"]) == {0, 1} and set(df["response"]) == {0, 1}


def test_unsupported_layout_raises():
    df = pd.DataFrame({"Subj_idx": [1, 1], "Stimulus": [1, 2], "Response": [1, 3], "Confidence": [1, 2]})
    with pytest.raises(UnsupportedDataset):
        normalize(df)
    with pytest.raises(UnsupportedDataset):
        normalize(pd.DataFrame({"foo": [1]}))


def test_fit_dataset_file_includes_participants(tmp_path):
    f = tmp_path / "data_Test_2020.csv"
    _write_confdb(f, n_subj=5, noise=0.0)
    res = fit_dataset_file(f)
    assert res["dataset"].iloc[0] == "Test_2020"
    assert res["included"].all()
    assert res["m_ratio"].median() == pytest.approx(1.0, abs=0.25)


def test_inclusion_criteria_exclude_short_sessions(tmp_path):
    f = tmp_path / "data_Short_2020.csv"
    _write_confdb(f, n_subj=2, trials=50)
    res = fit_dataset_file(f, FitCriteria(min_trials=100))
    assert not res["included"].any()
    assert (res["exclusion_reason"] == "too few trials").all()


def test_continuous_confidence_is_binned():
    rng = np.random.default_rng(3)
    _, _, tr = simulate_observer(400, 1.5, 0.3, seed=3)
    df = pd.DataFrame({"subject": 1, "stimulus": tr["stimulus"], "response": tr["response"],
                       "confidence": tr["rating"] * 20 + rng.uniform(0, 5, 400)})
    res = fit_subjects(df)
    assert res["included"].iloc[0]
    assert res["n_ratings"].iloc[0] == 4


def test_parse_reply_variants():
    assert parse_reply("ANSWER: TRUE\nCONFIDENCE: 4") == (1, 4)
    assert parse_reply("**ANSWER:** false\n**CONFIDENCE:** 2") == (0, 2)
    assert parse_reply("answer - True\nconfidence - 1") == (1, 1)
    assert parse_reply("I think it's true, pretty sure") is None
    assert parse_reply("ANSWER: TRUE\nCONFIDENCE: 7") is None


def test_models_go_through_same_pipeline_and_get_percentiles(tmp_path):
    hf = tmp_path / "data_H_2020.csv"
    _write_confdb(hf, n_subj=20, noise=0.8)
    human = fit_dataset_file(hf)
    _, _, tr = simulate_observer(500, 1.5, 0.0, seed=9)
    mf = tmp_path / "m.jsonl"
    with open(mf, "w") as f:
        for i in range(500):
            f.write(json.dumps({"model": "m", "condition": "c", "label": int(tr["stimulus"][i]),
                                "answer": int(tr["response"][i]), "confidence": int(tr["rating"][i])}) + "\n")
    models = fit_subjects(load_model_results([mf]), "models")
    pct = human_percentiles(human, models)
    # a noise-free observer should beat most noisy humans
    assert pct["human_percentile"].iloc[0] > 70
    assert pct["subject"].iloc[0] == "m | c"


def test_parse_logprob_response():
    import math

    from metagap import parse_logprob_response

    resp = {"choices": [{"logprobs": {"content": [{"token": "TRUE", "logprob": math.log(0.6), "top_logprobs": [
        {"token": "TRUE", "logprob": math.log(0.6)}, {"token": "FALSE", "logprob": math.log(0.2)},
        {"token": " True", "logprob": math.log(0.1)}, {"token": "Maybe", "logprob": math.log(0.05)}]}]}}]}
    ans, conf = parse_logprob_response(resp)
    assert ans == 1 and conf == pytest.approx(0.7 / 0.9)
    assert parse_logprob_response({"choices": [{"logprobs": None}]}) is None
    assert parse_logprob_response({"choices": [{"logprobs": {"content": [
        {"token": "Hmm", "logprob": -0.1, "top_logprobs": [{"token": "Hmm", "logprob": -0.1}]}]}}]}) is None


def test_continuous_logprob_confidence_fits():
    # logprob runs store confidence in [0.5, 1]; the fitting code bins it like any continuous scale
    rng = np.random.default_rng(7)
    _, _, tr = simulate_observer(500, 1.5, 0.3, seed=11)
    conf = 0.5 + 0.5 * (tr["rating"] - 1) / 3 * 0.98 + rng.uniform(0, 0.005, 500)
    df = pd.DataFrame({"subject": "m | logprob", "stimulus": tr["stimulus"], "response": tr["response"],
                       "confidence": conf})
    res = fit_subjects(df)
    assert res["included"].iloc[0]


def test_boolq_conversion(tmp_path):
    from metagap import boolq_to_items

    src = tmp_path / "dev.jsonl"
    rows = [{"question": f"is item {i} true", "passage": "x " * 900, "answer": i % 3 == 0, "title": "t"}
            for i in range(30)]
    src.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "items.csv"
    n = boolq_to_items(src, out, max_items=12)
    df = pd.read_csv(out)
    assert n == len(df) == 12
    assert df["label"].sum() == 6  # balanced
    assert df["statement"].str.contains("Claim: according to the passage").all()
    assert df["statement"].str.len().max() < 1400  # long passages truncated
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.jsonl"
        bad.write_text(json.dumps({"q": 1}))
        boolq_to_items(bad, tmp_path / "o.csv")
