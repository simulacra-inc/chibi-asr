import dataclasses
import itertools
import math

import numpy as np
import torch

from chibi_asr.infer import Recognizer, ctc_scores, decoder_scores, prefix_beam


def test_recognize_reads_the_audio_with_silence_around_it(tiny):
    samples = np.random.default_rng(5).standard_normal(16000).astype(np.float32) * 0.1
    silence = np.zeros(round(tiny.config.decoding.pad * 16000), np.float32)
    r = tiny.recognize(samples)
    assert r.frames == tiny.encoder_frames(len(samples) + 2 * len(silence))
    unpadded = Recognizer(dataclasses.replace(tiny.config, decoding=dataclasses.replace(tiny.config.decoding, pad=0.0)),
                          tiny.model)
    padded = unpadded.recognize(np.concatenate([silence, samples, silence]))
    assert (padded.text, padded.kana, padded.frames) == (r.text, r.kana, r.frames)


def test_audio_too_short_for_a_frame_gives_empty_results(tiny):
    unpadded = Recognizer(dataclasses.replace(tiny.config, decoding=dataclasses.replace(tiny.config.decoding, pad=0.0)),
                          tiny.model)
    r = unpadded.recognize(np.zeros(1359, np.float32))
    assert (r.text, r.kana, r.candidates, r.frames) == ("", "", [], 0)
    assert tiny.stream(np.zeros(1359, np.float32)).frames == 0
    assert unpadded.recognize(np.zeros(1360, np.float32)).frames == 1


def test_streaming_chunks_do_not_depend_on_later_audio(tiny):
    samples = np.random.default_rng(0).standard_normal(16000 * 3).astype(np.float32) * 0.1
    chunk, left = tiny.config.stream.chunk, tiny.config.stream.left
    whole = tiny.encode(tiny.log_mel(samples), chunk, left)
    for c in range(3):
        frames = chunk * (c + 1)
        # encoder frame t reads log-mel frames up to 4t + 6, which end at sample 160 (4t + 6) + 400
        part = tiny.encode(tiny.log_mel(samples[:160 * (4 * (frames - 1) + 6) + 400]), chunk, left)
        assert part.shape[0] == frames
        torch.testing.assert_close(part, whole[:frames], atol=1e-5, rtol=1e-5)


def brute_force_ctc(log_probs):
    """Every alignment of a small (T, V) matrix -> {labelling: log-probability}."""
    t, v = log_probs.shape
    out = {}
    for path in itertools.product(range(v), repeat=t):
        label = tuple(c for i, c in enumerate(path) if c != 0 and (i == 0 or c != path[i - 1]))
        p = sum(log_probs[i, c] for i, c in enumerate(path))
        out[label] = np.logaddexp(out.get(label, -np.inf), p)
    return out


def test_prefix_beam_and_ctc_scores_agree_with_every_alignment():
    rng = np.random.default_rng(1)
    t, v = 6, 5
    logits = np.full((t, v), -1e4)
    for i in range(t):         # the blank and two tokens per frame, so top 3 loses nothing
        for c in [0, *rng.choice(np.arange(1, v), 2, replace=False)]:
            logits[i, c] = rng.normal() * 2
    lp = torch.from_numpy(logits).log_softmax(-1).float().numpy()
    exact = brute_force_ctc(lp.astype(np.float64))
    found = prefix_beam(lp, beam=1000, top=3, blank_skip=1.0)
    assert found[0][0] == max(exact, key=exact.get)
    for label, score in found[:10]:
        assert math.isclose(score, exact[label], abs_tol=1e-4)
    scores = ctc_scores(torch.from_numpy(lp), [list(p) for p, _ in found[:10]], -1e9)
    assert np.allclose(scores, [exact[p] for p, _ in found[:10]], atol=1e-4)
    assert ctc_scores(torch.from_numpy(lp), [[1, 1, 1, 1]], -1e9) == [-1e9]   # four repeats need seven frames


def test_beam_scores_are_the_decoders_likelihoods(tiny):
    samples = np.random.default_rng(2).standard_normal(16000).astype(np.float32) * 0.1
    x = tiny.encode(tiny.log_mel(samples))
    n = torch.tensor([x.shape[0]])
    limit = max(tiny.config.decoding.min_length, int(x.shape[0] * tiny.config.decoding.length_ratio))
    beams = tiny.decoder_beam(x)
    assert len(beams) == tiny.config.decoding.beam
    for q, score in beams:
        with torch.no_grad():
            lp = tiny.model.decoder(torch.tensor([[0] + q]), x[None], n)[0].log_softmax(-1)
        steps = [lp[i, c] for i, c in enumerate(q)]
        if len(q) < limit:         # ended by the end mark, not by the length limit
            steps.append(lp[len(q), 0])
            assert math.isclose(decoder_scores(tiny.model, x[None], n, [q])[0], score, abs_tol=1e-4)
        assert math.isclose(float(sum(steps)), score, abs_tol=1e-4)


def test_recognize_picks_the_best_scoring_candidate(tiny):
    samples = np.random.default_rng(3).standard_normal(24000).astype(np.float32) * 0.1
    r = tiny.recognize(samples)
    d = tiny.config.decoding
    total = [c.decoder + d.w_ctc * c.ctc + d.b_len * len(c.tokens) for c in r.candidates]
    assert r.text == r.candidates[int(np.argmax(total))].text
    assert len({tuple(c.tokens) for c in r.candidates}) == len(r.candidates)
