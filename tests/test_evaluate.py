import numpy as np
import pytest

from chibi_asr.evaluate import BENCH_OUTPUTS, score, transcribe, weighted


def test_bench_overall_weights_subsets_by_hours_not_by_utterances():
    subsets = {"short": {"utterances": 900, "hours": 1.0, **{k: {"cer_strict": 0.1} for k in BENCH_OUTPUTS}},
               "long": {"utterances": 100, "hours": 3.0, **{k: {"cer_strict": 0.3} for k in BENCH_OUTPUTS}}}
    assert weighted(subsets)["rescored"]["cer_strict"] == pytest.approx(0.25)


def test_scoring_rescores_as_recognize_does_and_pools_sets(tiny):
    rng = np.random.default_rng(4)
    waves = [(rng.standard_normal(n) * 3000).astype(np.int16) for n in (8000, 16000, 24000)]
    texts = ["あい", "いう。", "うあい"]
    rows = transcribe(tiny, waves, [""] * 3, texts, stream=False)
    d = tiny.config.decoding
    scores = score(rows, d.w_ctc, d.b_len)
    assert [r["sel"] for r in rows] == [tiny.recognize(w.astype(np.float32) / 32768).text for w in waves]
    assert "kana" not in scores and scores["utterances"] == 3
    first, rest = score(rows[:1], d.w_ctc, d.b_len), score(rows[1:], d.w_ctc, d.b_len)
    chars = [len(t.rstrip("。")) for t in texts]
    pooled = (first["decoder"] * chars[0] + rest["decoder"] * sum(chars[1:])) / sum(chars)
    assert np.isclose(scores["decoder"], pooled)
