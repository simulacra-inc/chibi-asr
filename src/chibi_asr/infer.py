"""The reference computation, from 16 kHz samples to the reading and the display text, stage by stage.

    rec = load(folder)
    r = rec.recognize(samples)      # float samples in -1..1 at 16 kHz
    r.kana, r.ctc, r.beams, r.prefix, r.candidates, r.text
    s = rec.stream(samples)         # the streaming encoder's kana and display CTC

recognize reads the audio with `pad` seconds of silence added before and after it. The display text is chosen among
candidates (the decoder's beam search, the display CTC's greedy path and its prefix beam search) by decoder
log-likelihood + w_ctc * CTC log-probability + b_len * length. stream reads the audio as it is; audio too short for
one encoder frame (under 1,360 samples) gives it nothing.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .model import ChibiASR, subsampled


@dataclass
class Candidate:
    tokens: list
    text: str
    decoder: float
    ctc: float
    sources: str


@dataclass
class Result:
    kana: str
    ctc: str
    beams: list
    prefix: list
    candidates: list
    text: str
    frames: int


@dataclass
class Streamed:
    kana: str
    ctc: str
    frames: int


def ctc_greedy(log_probs):
    """(T, V) -> token ids: the best token per frame, repeats merged, blanks (0) dropped."""
    best = log_probs.argmax(-1).tolist()
    return [c for i, c in enumerate(best) if c != 0 and (i == 0 or c != best[i - 1])]


def _logaddexp(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def prefix_beam(log_probs, beam, top, blank_skip):
    """CTC prefix beam search on (T, V) numpy log-probabilities -> [(token tuple, log-probability)], best first. Each
    frame extends by its `top` tokens and the blank; a frame whose blank probability exceeds blank_skip only adds the
    blank."""
    beams = {(): (0.0, -math.inf)}            # prefix -> (ending in blank, ending in a token)
    skip = math.log(blank_skip)
    for t in range(log_probs.shape[0]):
        row = log_probs[t]
        if row[0] > skip:
            beams = {p: (_logaddexp(pb, pnb) + row[0], -math.inf) for p, (pb, pnb) in beams.items()}
            continue
        k = min(top, len(row) - 1)
        cand = set(np.argpartition(-row, k)[:k].tolist()) | {0}
        nxt = {}
        for prefix, (pb, pnb) in beams.items():
            total = _logaddexp(pb, pnb)
            for c in cand:
                c = int(c)
                p = row[c]
                if c == 0:
                    b0, n0 = nxt.get(prefix, (-math.inf, -math.inf))
                    nxt[prefix] = (_logaddexp(b0, total + p), n0)
                    continue
                ext = prefix + (c,)
                b0, n0 = nxt.get(ext, (-math.inf, -math.inf))
                if prefix and prefix[-1] == c:  # a repeat is a new token only after a blank
                    nxt[ext] = (b0, _logaddexp(n0, pb + p))
                    b1, n1 = nxt.get(prefix, (-math.inf, -math.inf))
                    nxt[prefix] = (b1, _logaddexp(n1, pnb + p))
                else:
                    nxt[ext] = (b0, _logaddexp(n0, total + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: -_logaddexp(*kv[1]))[:beam])
    return sorted(((p, _logaddexp(*s)) for p, s in beams.items()), key=lambda x: -x[1])


@torch.no_grad()
def decoder_beam(model, x, n, decoding):
    """Beam search on one utterance: x (1, T, d), n (1,) -> [(tokens, log-likelihood with the end mark)], at most
    `beam`, best first by log-likelihood per token (end mark included). A hypothesis ends at the end mark or at the
    length limit; the search stops once `beam` have ended and the best open one is worse per token than the best
    ended. The decoder always runs on `beam` rows, unfilled ones included, as the reference outputs were made."""
    beam = decoding.beam
    limit = int((n.float() * decoding.length_ratio).long().clamp(min=decoding.min_length)[0])
    xk, nk = x.repeat_interleave(beam, 0), n.repeat_interleave(beam)
    tokens = torch.zeros(beam, 1, dtype=torch.long, device=x.device)
    scores = torch.full((beam,), -math.inf, device=x.device)
    scores[0] = 0.0
    finished = []
    for step in range(limit):
        lp = F.log_softmax(model.decoder(tokens, xk, nk)[:, -1].float(), -1)
        v = lp.shape[1]
        top, idx = (scores[:, None] + lp).view(1, beam * v).topk(2 * beam, -1)
        rows = tokens.new_zeros(beam, tokens.shape[1] + 1)
        new_scores = torch.full((beam,), -math.inf, device=x.device)
        k = 0
        for sc, j in zip(top[0].tolist(), idx[0].tolist()):
            if sc == -math.inf:
                break
            src, tok = divmod(j, v)
            prev = tokens[src, 1:].tolist()
            if tok == 0 or step + 1 >= limit:
                finished.append((prev if tok == 0 else prev + [tok], sc))
                continue
            if k < beam:
                rows[k, :-1] = tokens[src]
                rows[k, -1] = tok
                new_scores[k] = sc
                k += 1
        best_done = max((s / (len(q) + 1) for q, s in finished), default=-math.inf)
        if k == 0 or (len(finished) >= beam and new_scores[0].item() / (step + 2) < best_done):
            break
        tokens, scores = rows, new_scores
    return sorted(finished, key=lambda t: -t[1] / (len(t[0]) + 1))[:beam]


@torch.no_grad()
def decoder_scores(model, x, n, candidates):
    """x (1, T, d), n (1,) and token lists -> the decoder log-likelihood of each, end mark included."""
    k = len(candidates)
    u = max(len(c) for c in candidates) + 1
    inp = torch.zeros(k, u, dtype=torch.long, device=x.device)
    tgt = torch.full((k, u), -100, dtype=torch.long, device=x.device)
    for i, c in enumerate(candidates):
        if c:
            inp[i, 1:len(c) + 1] = torch.tensor(c, device=x.device)
            tgt[i, :len(c)] = torch.tensor(c, device=x.device)
        tgt[i, len(c)] = 0
    lp = F.log_softmax(model.decoder(inp, x.expand(k, -1, -1), n.expand(k)).float(), -1)
    picked = lp.gather(-1, tgt.clamp(min=0)[..., None])[..., 0] * (tgt >= 0)
    return picked.sum(1).tolist()


def ctc_scores(log_probs, candidates, unaligned):
    """(T, V) CPU log-probabilities and token lists -> the CTC log-probability of each; `unaligned` for a candidate the
    frames cannot hold."""
    t, k = log_probs.shape[0], len(candidates)
    target = torch.tensor([c for q in candidates for c in q] or [0], dtype=torch.long)
    out = (-F.ctc_loss(log_probs[:, None].expand(t, k, -1), target, torch.full((k,), t, dtype=torch.long),
                       torch.tensor([len(q) for q in candidates]), reduction="none")).tolist()
    return [c if math.isfinite(c) else unaligned for c in out]


class Recognizer:
    def __init__(self, config, model, device="cpu"):
        self.config, self.model, self.device = config, model.eval().to(device), torch.device(device)
        self.kana_shown = list(config.kana_tokens)
        self.text_shown = config.text_shown

    def kana(self, tokens):
        return "".join(self.kana_shown[c] for c in tokens)

    def text(self, tokens):
        return "".join(self.text_shown[c] for c in tokens)

    def encoder_frames(self, samples):
        """Encoder frames that `samples` samples give."""
        frames = (samples - self.config.audio.window) // self.config.audio.hop + 1
        return int(subsampled(torch.tensor(max(frames, 0))))

    # Stages. Tensors carry no batch dimension here; inside, each runs as a batch of one.

    @torch.no_grad()
    def log_mel(self, samples):
        """Samples in -1..1 -> normalised log-mel (T, n_mels)."""
        if self.encoder_frames(len(samples)) == 0:
            raise ValueError(f"{len(samples)} samples give no encoder frame")
        wav = torch.as_tensor(np.asarray(samples, np.float32), device=self.device)[None]
        return self.model.fbank(wav, torch.tensor([wav.shape[1]], device=self.device))[0][0]

    @torch.no_grad()
    def subsample(self, feats):
        """(T, n_mels) -> the convolutions' output (T', d)."""
        return self.model.subsample(feats[None], torch.tensor([feats.shape[0]], device=self.device))[0][0]

    @torch.no_grad()
    def encode(self, feats, chunk=0, left=0):
        """(T, n_mels) -> encoder output (T', d); chunk and left as in model.attention_mask."""
        n = torch.tensor([feats.shape[0]], device=self.device)
        return self.model.encode(feats[None], n, chunk, left)[0][0]

    @torch.no_grad()
    def kana_log_probs(self, x):
        return self.model.kana_log_probs(x[None])[0]

    @torch.no_grad()
    def text_log_probs(self, x):
        return self.model.text_log_probs(x[None])[0]

    def decoder_beam(self, x):
        """(T', d) -> [(tokens, log-likelihood)]."""
        return decoder_beam(self.model, x[None], torch.tensor([x.shape[0]], device=self.device),
                            self.config.decoding)

    def prefix_beam(self, text_lp):
        d = self.config.decoding
        return prefix_beam(text_lp.cpu().numpy(), d.ctc_beam, d.ctc_top, d.blank_skip)

    def candidates(self, x, text_lp, beams, prefix):
        """The beam search's results, the CTC greedy path and the prefix beam search's results, each once (its
        sources joined by +), with their decoder and CTC scores."""
        listed = [(q, f"attb{j}") for j, (q, _) in enumerate(beams)] + [(ctc_greedy(text_lp), "ctc")]
        listed += [(list(p), f"ctcb{j}") for j, (p, _) in enumerate(prefix)]
        seqs, sources = [], []
        for q, src in listed:
            if q in seqs:
                sources[seqs.index(q)] += "+" + src
            else:
                seqs.append(q)
                sources.append(src)
        dec = decoder_scores(self.model, x[None], torch.tensor([x.shape[0]], device=self.device), seqs)
        ctc = ctc_scores(text_lp.cpu(), seqs, self.config.decoding.unaligned_ctc)
        return [Candidate(q, self.text(q), d, c, s) for q, d, c, s in zip(seqs, dec, ctc, sources)]

    def select(self, candidates):
        """Index of the candidate with the highest decoder + w_ctc * CTC + b_len * length (the first on a tie)."""
        d = self.config.decoding
        return max(range(len(candidates)),
                   key=lambda j: candidates[j].decoder + d.w_ctc * candidates[j].ctc + d.b_len * len(candidates[j].tokens))

    def recognize(self, samples):
        """The whole utterance, with `pad` seconds of silence on each side. Without it, on audio cut tightly around
        speech, both CTC heads often write nothing and the rescoring takes the empty text: 819 of TEDxJP-10K's 9,200
        utterances in asr-ja-bench v1.1 (2026-11-23)."""
        silence = np.zeros(round(self.config.decoding.pad * self.config.audio.sample_rate), np.float32)
        samples = np.concatenate([silence, np.asarray(samples, np.float32), silence])
        if self.encoder_frames(len(samples)) == 0:
            return Result("", "", [], [], [], "", 0)
        x = self.encode(self.log_mel(samples))
        kana = self.kana(ctc_greedy(self.kana_log_probs(x)))
        text_lp = self.text_log_probs(x)
        beams = self.decoder_beam(x)
        prefix = self.prefix_beam(text_lp)
        cands = self.candidates(x, text_lp, beams, prefix)
        return Result(kana=kana, ctc=self.text(ctc_greedy(text_lp)), beams=[(self.text(q), s) for q, s in beams],
                      prefix=[(self.text(p), s) for p, s in prefix], candidates=cands,
                      text=cands[self.select(cands)].text, frames=x.shape[0])

    def stream(self, samples):
        """The kana and display CTC of the streaming encoder (chunk and left from the config). Each chunk's output
        depends only on audio up to the chunk's end and 720 samples past it, so it equals running chunk by chunk."""
        if self.encoder_frames(len(samples)) == 0:
            return Streamed("", "", 0)
        x = self.encode(self.log_mel(samples), self.config.stream.chunk, self.config.stream.left)
        return Streamed(kana=self.kana(ctc_greedy(self.kana_log_probs(x))),
                        ctc=self.text(ctc_greedy(self.text_log_probs(x))), frames=x.shape[0])


def load(folder, device="cpu"):
    config, state = C.read(folder)
    model = ChibiASR(config)
    model.load_state_dict(state)
    return Recognizer(config, model, device)
