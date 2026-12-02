"""Error rates: the display after text.eval_form on both sides, and the kana without `_` and `？`; asr-ja-bench with jacer.

`chibi-asr evaluate <checkpoint> --test fleurs=fleurs_test.npz ... --dev fleurs=fleurs_dev.npz ...`
transcribes every set with infer.Recognizer, chooses w_ctc and b_len on the first 2,000 utterances of each dev set (the
mean of their display error rates), and scores the test sets with them. --write puts the chosen weights into the
checkpoint's config.json.

`--bench jsut=jsut.npz ...` scores asr-ja-bench's subsets as Haas-ASR's examples/evaluate_asr_ja_bench.py reports the
benchmark: jacer's CER strict, flex and kana, micro-averaged within each subset and weighted by hours over them. jacer
(the bench dependency group) pins every dictionary and table its scores depend on.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .data import load_eval
from .infer import ctc_greedy, load
from .text import eval_form, kana_only

W_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
B_GRID = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
DEV_LIMIT = 2000


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ca != cb))
    return row[-1]


def cer(pairs):
    """[(hypothesis, reference)] -> errors / reference characters."""
    return sum(edit_distance(h, r) for h, r in pairs) / max(1, sum(len(r) for _, r in pairs))


def display_cer(hyps, texts):
    return cer([(eval_form(h), eval_form(t)) for h, t in zip(hyps, texts)])


def kana_cer(hyps, targets):
    return cer([(kana_only(h), kana_only(t)) for h, t in zip(hyps, targets)])


@torch.no_grad()
def quick(model, config, sets, device, batch_seconds):
    """For training: batched greedy CTC of each set {name: (waves, targets, texts)} with the whole-utterance and the
    streaming encoder -> {name/metric: error rate} of the kana and the display CTC."""
    was_training = model.training
    model.eval()
    kana_shown, text_shown = list(config.kana_tokens), config.text_shown
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    results = {}
    for name, (waves, targets, texts) in sets.items():
        for mode, (chunk, left) in {"full": (0, 0), "stream": (config.stream.chunk, config.stream.left)}.items():
            out = [None] * len(waves)
            order = np.argsort([len(w) for w in waves])
            s = 0
            while s < len(order):
                e = s + 1
                while e < len(order) and len(waves[order[e]]) * (e - s + 1) <= batch_seconds * 16000:
                    e += 1
                lengths = torch.tensor([len(waves[i]) for i in order[s:e]])
                wav = torch.zeros(e - s, max(int(lengths.max()), 400))
                for k, i in enumerate(order[s:e]):
                    wav[k, :len(waves[i])] = torch.from_numpy(waves[i].astype(np.float32) / 32768)
                with autocast:
                    feats, n = model.fbank(wav.to(device), lengths.to(device))
                    x, n, _ = model.encode(feats, n, chunk, left)
                    kana, text = model.kana_log_probs(x), model.text_log_probs(x)
                for j, i in enumerate(order[s:e]):
                    t = int(n[j])
                    out[i] = ("".join(kana_shown[c] for c in ctc_greedy(kana[j, :t])),
                              "".join(text_shown[c] for c in ctc_greedy(text[j, :t])))
                s = e
            results[f"{name}/kana-{mode}"] = kana_cer([o[0] for o in out], targets)
            results[f"{name}/ctc-{mode}"] = display_cer([o[1] for o in out], texts)
    model.train(was_training)
    return results


def transcribe(rec, waves, targets, texts, stream):
    rows = []
    for w, target, text in zip(waves, targets, texts):
        samples = w.astype(np.float32) / 32768
        r = rec.recognize(samples)
        rows.append({"text": text, "target": target, "seconds": len(w) / 16000, "kana": r.kana, "ctc": r.ctc,
                     "decoder": r.beams[0][0] if r.beams else "",
                     "cands": [[c.text, c.decoder, c.ctc, len(c.tokens)] for c in r.candidates]})
        if stream:
            rows[-1]["kana_stream"] = rec.stream(samples).kana
    return rows


def pick(row, w, b):
    """Index of the chosen candidate (as infer.Recognizer.select), None when there is none."""
    cands = row["cands"]
    return max(range(len(cands)), key=lambda j: cands[j][1] + w * cands[j][2] + b * cands[j][3]) if cands else None


def score(rows, w, b):
    """Transcribed rows -> error rates of the rescored text (chosen with w and b), the decoder's best beam and the
    display CTC, and of the kana where the rows have kana targets."""
    for r in rows:
        j = pick(r, w, b)
        r["sel"] = "" if j is None else r["cands"][j][0]
    texts, targets = [r["text"] for r in rows], [r["target"] for r in rows]
    out = {"utterances": len(rows), "rescored": display_cer([r["sel"] for r in rows], texts),
           "decoder": display_cer([r["decoder"] for r in rows], texts),
           "display CTC": display_cer([r["ctc"] for r in rows], texts)}
    if all(targets):
        out["kana"] = kana_cer([r["kana"] for r in rows], targets)
        if "kana_stream" in rows[0]:
            out["kana stream"] = kana_cer([r["kana_stream"] for r in rows], targets)
    return out


def show(name, scores):
    return f"{name}: {scores['utterances']} utterances, " + ", ".join(
        f"{k} {v:.2%}" for k, v in scores.items() if k != "utterances")


BENCH_OUTPUTS = {"rescored": "sel", "decoder": "decoder", "display CTC": "ctc"}


def bench(sets, w, b):
    """{subset: transcribed rows} of asr-ja-bench -> jacer's scores of each output, per subset and weighted."""
    import jacer
    scores = {}
    for name, rows in sets.items():
        for r in rows:
            j = pick(r, w, b)
            r["sel"] = "" if j is None else r["cands"][j][0]
        refs = [r["text"] for r in rows]
        scores[name] = {"utterances": len(rows), "hours": sum(r["seconds"] for r in rows) / 3600,
                        **{k: jacer.cer(refs, [r[f] for r in rows], jacer.METRICS) for k, f in BENCH_OUTPUTS.items()}}
    return {"subsets": scores, "weighted": weighted(scores), "scoring": jacer.scoring_environment()}


def weighted(subsets):
    """{subset: {"hours", output: {metric: rate}}} -> {output: {metric: the rates' mean weighted by hours}}."""
    total = sum(s["hours"] for s in subsets.values())
    first = next(iter(subsets.values()))
    return {k: {m: sum(s[k][m] * s["hours"] for s in subsets.values()) / total for m in first[k]}
            for k in BENCH_OUTPUTS}


def show_bench(scores):
    lines = []
    for name, s in [*scores["subsets"].items(), ("weighted", scores["weighted"])]:
        lines.append(f"{name}: " + "; ".join(f"{k} " + ", ".join(f"{m} {v:.2%}" for m, v in s[k].items())
                                             for k in BENCH_OUTPUTS))
    return "\n".join(lines)


def choose_weights(dev):
    """{name: rows} -> (w_ctc, b_len) with the lowest mean display error rate over the dev sets."""
    counted = []
    for rows in dev.values():
        refs = [eval_form(r["text"]) for r in rows]
        errors = [[edit_distance(eval_form(c[0]), ref) for c in r["cands"]] for r, ref in zip(rows, refs)]
        counted.append((rows, refs, errors))
    rates = {}
    for w, b in itertools.product(W_GRID, B_GRID):
        per_set = []
        for rows, refs, errors in counted:
            wrong = 0
            for r, ref, e in zip(rows, refs, errors):
                j = pick(r, w, b)
                wrong += len(ref) if j is None else e[j]
            per_set.append(wrong / max(1, sum(map(len, refs))))
        rates[w, b] = np.mean(per_set)
    return min(rates, key=rates.get)


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr evaluate")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--test", action="append", default=[], help="name=npz (repeatable)")
    ap.add_argument("--dev", action="append", default=[], help="name=npz (repeatable); chooses w_ctc and b_len")
    ap.add_argument("--bench", action="append", default=[], help="subset=npz of asr-ja-bench (repeatable); jacer")
    ap.add_argument("--out", type=Path, help="folder for each set's rows as JSON and scores.json")
    ap.add_argument("--write", action="store_true", help="write the chosen w_ctc and b_len into config.json")
    args = ap.parse_args(argv)
    rec = load(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    dev = {}
    for spec in args.dev:
        name, path = spec.split("=", 1)
        dev[name] = transcribe(rec, *load_eval(path, DEV_LIMIT), stream=False)
    d = rec.config.decoding
    w, b = choose_weights(dev) if dev else (d.w_ctc, d.b_len)
    print(f"w_ctc {w}, b_len {b}" + (" (chosen on dev)" if dev else " (from the checkpoint)"), flush=True)
    scores, every = {}, []
    for spec in args.test:
        name, path = spec.split("=", 1)
        rows = transcribe(rec, *load_eval(path), stream=True)
        scores[name] = score(rows, w, b)
        every += rows
        print(show(name, scores[name]), flush=True)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"test-{name}.json").write_text(json.dumps(rows, ensure_ascii=False))
    if len(args.test) > 1:
        scores["all"] = score(every, w, b)
        print(show("all", scores["all"]), flush=True)
    if args.bench:
        sets = {}
        for spec in args.bench:
            name, path = spec.split("=", 1)
            sets[name] = transcribe(rec, *load_eval(path), stream=False)
        scores["asr-ja-bench"] = bench(sets, w, b)
        print(show_bench(scores["asr-ja-bench"]), flush=True)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            for name, rows in sets.items():
                (args.out / f"bench-{name}.json").write_text(json.dumps(rows, ensure_ascii=False))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "scores.json").write_text(json.dumps({"w_ctc": w, "b_len": b, "test": scores}, indent=1))
    if args.write:
        path = args.checkpoint / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["decoding"].update(w_ctc=w, b_len=b)
        C.from_dict(config)
        path.write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote w_ctc {w}, b_len {b} into {path}")
    return scores
