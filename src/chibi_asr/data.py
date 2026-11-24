"""What training reads.

- Audio: an index of JSON lines, one per utterance, {name, tar, offset, size, samples, text, target}, next to tars of
  16 kHz FLAC files. `tar` names the tar (000.jsonl indexes 000.tar), `offset` and `size` locate the FLAC inside it,
  `target` is the kana label. prepare/reazon.py and prepare/common_voice.py make them.
- Text pairs: gzipped JSON lines {text, target}, a sentence and its spec v3 reading.
- Evaluation sets: npz with wav (int16 joined), off, text and target.
"""
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .text import display_target, kana_target


def index_files(spec):
    """A folder (all *.jsonl in it) or comma-separated file patterns."""
    files = []
    for pattern in spec.split(","):
        p = Path(pattern)
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else sorted(p.parent.glob(p.name))
    if not files:
        raise FileNotFoundError(f"no index files in {spec}")
    return files


def load_sources(sources):
    """[(index spec, tar folder, weight)] -> (rows, {(source, tar name): tar path}). Each row gets `src`, the number of
    its source."""
    rows, tar_paths, jobs = [], {}, []
    for k, (spec, tars, _) in enumerate(sources):
        for p in index_files(spec):
            tar_paths[(k, p.stem)] = str(Path(tars) / f"{p.stem}.tar")
            jobs.append((k, p))
    # Reading 3,500 index files one by one from a Modal volume took 40 minutes.
    with ThreadPoolExecutor(64) as pool:
        for (k, _), data in zip(jobs, pool.map(lambda job: job[1].read_bytes(), jobs)):
            for line in data.decode("utf-8").splitlines():
                r = json.loads(line)
                r["src"] = k
                rows.append(r)
    return rows, tar_paths


def is_valid(name):
    """The held-out validation utterances: one in 500 by the hash of the name."""
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little") % 500 == 0


def read_through(path):
    """Read a file once from start to end, which warms the volume's cache (about 300 MB/s in order)."""
    with open(path, "rb") as f:
        while f.read(1 << 24):
            pass


class Table:
    """The utterances as numpy arrays: a list of dicts handed to DataLoader workers is copied into each of them."""

    def __init__(self, rows, tar_paths, kana_id, text_id):
        keys = sorted(tar_paths)
        tar_of = {key: i for i, key in enumerate(keys)}
        self.tar_paths = [tar_paths[key] for key in keys]
        self.src = np.array([r["src"] for r in rows], np.int8)
        self.tar = np.array([tar_of[(r["src"], r["tar"])] for r in rows], np.int16)
        self.offset = np.array([r["offset"] for r in rows], np.int64)
        self.size = np.array([r["size"] for r in rows], np.int64)
        self.samples = np.array([r["samples"] for r in rows], np.int64)
        ys = [np.array([kana_id[c] for c in r["target"]], np.uint8) for r in rows]
        self.y, self.y_off = np.concatenate(ys), np.cumsum([0] + [len(y) for y in ys])
        ts = [np.array([text_id.get(c, 1) for c in display_target(r["text"])], np.uint16) for r in rows]
        self.t, self.t_off = np.concatenate(ts), np.cumsum([0] + [len(t) for t in ts])
        self.targets = [r["target"] for r in rows]
        self.texts = [r["text"] for r in rows]
        self.files = {}
        self.pool = None

    def __len__(self):
        return len(self.samples)

    def audio(self, i):
        import soundfile as sf
        t = int(self.tar[i])
        if t not in self.files:
            self.files[t] = open(self.tar_paths[t], "rb")
        data = os.pread(self.files[t].fileno(), int(self.size[i]), int(self.offset[i]))   # threads share files
        wav, _ = sf.read(io.BytesIO(data), dtype="int16")
        return wav

    def __getitems__(self, indices):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(8)
        return list(self.pool.map(self.__getitem__, indices))

    def __getitem__(self, i):
        return self.audio(i), self.y[self.y_off[i]:self.y_off[i + 1]], self.t[self.t_off[i]:self.t_off[i + 1]]

    def fits(self, i):
        """Whether CTC can align both labels even at speed 1.1 (frames >= tokens + repeats)."""
        need = 0
        for y in (self.y[self.y_off[i]:self.y_off[i + 1]], self.t[self.t_off[i]:self.t_off[i + 1]]):
            need = max(need, len(y) + int((y[1:] == y[:-1]).sum()))
        frames = (int(self.samples[i] / 1.1) - 400) // 160 + 1
        for _ in range(2):                  # as model.subsampled, in plain integers for 14 million rows
            frames = (frames - 3) // 2 + 1
        return 0 < need <= frames


def collate(items):
    """[(audio, label, ...)] -> [audio (B, N) int16, lengths, then for each label: joined, lengths]."""
    lengths = torch.tensor([len(it[0]) for it in items])
    wav = torch.zeros(len(items), max(int(lengths.max()), 400), dtype=torch.int16)
    for k, it in enumerate(items):
        wav[k, :len(it[0])] = torch.from_numpy(it[0])
    out = [wav, lengths]
    for j in range(1, len(items[0])):
        out.append(torch.from_numpy(np.concatenate([it[j] for it in items]).astype(np.int64)))
        out.append(torch.tensor([len(it[j]) for it in items]))
    return out


class Batches(torch.utils.data.Sampler):
    """Endless batches of utterances of similar length, padded length times count within batch_seconds. Each batch
    comes from one source, picked by weight. Within a source, tars are taken in random groups of group_hours, and the
    next group's tars are read ahead in the background: reading freshly written tars at random from the volume took
    50-400 ms per utterance. ReazonSpeech tars split utterances by a hash of the name, so a group of few tars is not
    biased to a programme or a speaker."""

    def __init__(self, table, pools, batch_seconds, group_hours):
        self.table = table
        self.pools = [(np.asarray(index), weight) for index, weight in pools]
        self.budget = batch_seconds * 16000
        self.group_hours = group_hours
        self.warmer = None

    def __iter__(self):
        streams = [self.one(index) for index, _ in self.pools]
        weights = np.array([w for _, w in self.pools], float)
        weights /= weights.sum()
        while True:
            yield next(streams[np.random.choice(len(streams), p=weights)])

    def groups(self, index):
        tars = self.table.tar[index]
        order = np.argsort(tars, kind="stable")
        ids, starts = np.unique(tars[order], return_index=True)
        members = np.split(index[order], starts[1:])
        hours = np.array([self.table.samples[m].sum() / 16000 / 3600 for m in members])
        while True:
            group, total = [], 0.0
            for j in np.random.permutation(len(members)):
                group.append(j)
                total += hours[j]
                if total >= self.group_hours:
                    yield [int(ids[g]) for g in group], np.concatenate([members[g] for g in group])
                    group, total = [], 0.0
            if group:
                yield [int(ids[g]) for g in group], np.concatenate([members[g] for g in group])

    def warm(self, tar_ids):
        if self.warmer is None:  # made after the workers fork
            self.warmer = ThreadPoolExecutor(4)
        for t in tar_ids:
            self.warmer.submit(read_through, self.table.tar_paths[t])

    def one(self, index):
        groups = self.groups(index)
        next_tars, next_index = next(groups)
        self.warm(next_tars)
        while True:
            index = next_index
            next_tars, next_index = next(groups)
            self.warm(next_tars)
            order = np.random.permutation(index)
            batches = []
            for s in range(0, len(order), 20000):
                part = order[s:s + 20000]
                part = part[np.argsort(self.table.samples[part])]
                batch, longest = [], 0
                for i in part:
                    n = int(self.table.samples[i])
                    if batch and max(longest, n) * (len(batch) + 1) > self.budget:
                        batches.append(batch)
                        batch, longest = [], 0
                    batch.append(int(i))
                    longest = max(longest, n)
                if batch:
                    batches.append(batch)
            random.shuffle(batches)
            yield from batches


# ---------- text pairs ----------

def encode_text_file(job):
    """(file, kana tokens, display tokens) -> kana ids joined, kana lengths, display ids joined, display lengths."""
    path, kana_tokens, text_tokens = job
    kana_id = {c: i for i, c in enumerate(kana_tokens)}
    text_id = {c: i for i, c in enumerate(text_tokens)}
    kanas, texts = [], []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text = display_target(r["text"])
            kana = kana_target(r["target"], r["text"])
            if not (1 <= len(text) <= 200 and 1 <= len(kana) <= 150) or any(c not in kana_id for c in kana):
                continue
            kanas.append(np.array([kana_id[c] for c in kana], np.uint8))
            texts.append(np.array([text_id.get(c, 1) for c in text], np.uint16))
    if not kanas:
        return np.zeros(0, np.uint8), np.zeros(0, np.int64), np.zeros(0, np.uint16), np.zeros(0, np.int64)
    return (np.concatenate(kanas), np.array([len(k) for k in kanas]),
            np.concatenate(texts), np.array([len(t) for t in texts]))


def load_text_pairs(pattern, kana_tokens, text_tokens):
    """Read before the audio index: forking a process that holds the index copies its memory."""
    p = Path(pattern)
    files = sorted(p.glob("*.jsonl*")) if p.is_dir() else sorted(p.parent.glob(p.name))
    if not files:
        raise FileNotFoundError(f"no text pairs in {pattern}")
    with multiprocessing.get_context("fork").Pool(min(16, len(files))) as pool:
        parts = pool.map(encode_text_file, [(f, kana_tokens, text_tokens) for f in files], chunksize=1)
    kana = np.concatenate([q[0] for q in parts])
    kana_off = np.cumsum(np.r_[0, np.concatenate([q[1] for q in parts])])
    text = np.concatenate([q[2] for q in parts])
    text_off = np.cumsum(np.r_[0, np.concatenate([q[3] for q in parts])])
    return kana, kana_off, text, text_off


def noisy_kana(src, n_kana, rng, prob, rate):
    """With probability prob, substitute, drop and insert kana at a rate of up to `rate` (never the blank)."""
    if rng.random() >= prob:
        return src
    rate = rng.random() * rate
    r = rng.random(len(src))
    out = np.where(r < 2 * rate / 3, rng.integers(1, n_kana, len(src)), src)[r >= rate / 3]
    extra = rng.random(len(out)) < rate / 3
    if extra.any():
        pos = np.flatnonzero(extra) + 1
        out = np.insert(out, pos, rng.integers(1, n_kana, len(pos)))
    return (out if len(out) else src[:1]).astype(np.uint8)


def text_batch(pairs, rng, n_kana, kana_budget, max_text, noise_prob, noise_rate):
    """Random pairs up to kana_budget kana -> input kana repeated 2-4 frames each (B, T) and frames, the clean kana
    joined and lengths, decoder input and target (B, U), display joined and lengths."""
    kana, kana_off, text, text_off = pairs
    picked, total = [], 0
    while True:
        i = int(rng.integers(len(kana_off) - 1))
        k = int(kana_off[i + 1] - kana_off[i])
        if picked and total + k > kana_budget:
            break
        picked.append(i)
        total += k
    clean = [kana[kana_off[i]:kana_off[i + 1]] for i in picked]
    srcs = [np.repeat(x, rng.integers(2, 5, len(x)))
            for x in (noisy_kana(c, n_kana, rng, noise_prob, noise_rate) for c in clean)]
    texts = [text[text_off[i]:text_off[i + 1]][:max_text].astype(np.int64) for i in picked]
    src = np.zeros((len(picked), max(len(x) for x in srcs)), np.int64)
    inp, tgt = decoder_io(texts)
    for j, x in enumerate(srcs):
        src[j, :len(x)] = x
    t_ = lambda x: torch.from_numpy(np.asarray(x))
    return (t_(src), t_([len(x) for x in srcs]), t_(np.concatenate(clean).astype(np.int64)), t_([len(c) for c in clean]),
            inp, tgt, t_(np.concatenate(texts)), t_([len(t) for t in texts]))


def decoder_io(seqs):
    """Token sequences -> decoder input (B, U) starting with 0, and target (B, U) ending with 0, padded with -100."""
    u = max(len(t) for t in seqs) + 1
    inp = torch.zeros(len(seqs), u, dtype=torch.long)
    tgt = torch.full((len(seqs), u), -100, dtype=torch.long)
    for i, t in enumerate(seqs):
        t = torch.as_tensor(t, dtype=torch.long)
        inp[i, 1:len(t) + 1] = t
        tgt[i, :len(t)] = t
        tgt[i, len(t)] = 0
    return inp, tgt


class TextBatches:
    """Text batches made ahead in a background thread."""

    def __init__(self, device, seed, **kwargs):
        import queue
        import threading
        self.device = device
        self.queue = queue.Queue(maxsize=4)
        rng = np.random.default_rng(seed)
        pin = device.type == "cuda"
        make = lambda: [x.pin_memory() if pin else x for x in text_batch(rng=rng, **kwargs)]
        threading.Thread(target=lambda: [self.queue.put(make()) for _ in iter(int, 1)], daemon=True).start()

    def next(self):
        return [x.to(self.device, non_blocking=True) for x in self.queue.get()]


# ---------- evaluation sets ----------

def load_eval(path, limit=None):
    """npz -> (waves, kana targets, transcripts). d["wav"] makes a new copy on every access, so it is read once
    (reading it per utterance took 39 GB for JSUT's 500)."""
    d = np.load(path)
    wav, off = d["wav"], d["off"]
    n = len(off) - 1 if limit is None else min(limit, len(off) - 1)
    return [wav[off[k]:off[k + 1]] for k in range(n)], [str(t) for t in d["target"][:n]], [str(t) for t in d["text"][:n]]
