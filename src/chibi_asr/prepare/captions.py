"""The ReazonSpeech captions worth training on: the index rows whose caption Whisper large-v3 disagrees with by at most
15% (error rate of Whisper against the caption, both in text.eval_form), written as another index (index-wcer15).
Labels stay the captions; Whisper only selects. Rows without a Whisper transcript are left out. Most large
disagreements are captions that write only part of the speech, or Whisper mishearing."""
import argparse
import gzip
import json
from pathlib import Path

LIMIT = 0.15


def disagreement(path):
    """A transcript file of prepare/whisper.py -> [(name, disagreement)]."""
    from rapidfuzz.distance import Levenshtein

    from ..text import eval_form
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            c, w = eval_form(r["caption"]), eval_form(r["whisper"])
            out.append((r["name"], Levenshtein.distance(w, c) / max(1, len(c))))
    return out


def select(rate, index_all, out):
    """{name: disagreement}, the full index folder -> the selected index folder; returns a line to log."""
    out.mkdir(parents=True, exist_ok=True)
    kept = total = kept_samples = all_samples = 0
    for p in sorted(index_all.glob("*.jsonl")):
        lines = []
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            total, all_samples = total + 1, all_samples + r["samples"]
            if rate.get(r["name"], 9.0) <= LIMIT:
                lines.append(line)
                kept, kept_samples = kept + 1, kept_samples + r["samples"]
        (out / p.name).write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    hours = lambda samples: samples / 16000 / 3600
    return f"kept {kept:,} of {total:,} ({hours(kept_samples):,.0f} of {hours(all_samples):,.0f} h)"


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare captions", description=__doc__)
    ap.add_argument("raw", type=Path, help="the transcripts of prepare whisper")
    ap.add_argument("index_all", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    rate = {}
    for path in sorted(args.raw.rglob("*.jsonl.gz")):
        rate.update(disagreement(path))
    print(select(rate, args.index_all, args.out))
