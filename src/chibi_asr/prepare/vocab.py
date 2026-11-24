"""The display vocabulary: every character seen at least 3 times in the display targets of the training indexes
(all of ReazonSpeech, Common Voice train and other), and ALWAYS. 0 is the CTC blank (the decoder's start and end
mark), 1 is <unk>. Written as {"tokens": [...]}."""
import argparse
import json
from collections import Counter
from pathlib import Path

ALWAYS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") + list("、。？！%. ")


def count_file(path):
    from ..text import display_target
    counts = Counter()
    for line in open(path, encoding="utf-8"):
        counts.update(display_target(json.loads(line)["text"]))
    return counts


def write(counts, out):
    tokens = ["<blank>", "<unk>"] + sorted(set(c for c, n in counts.items() if n >= 3) | set(ALWAYS))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tokens": tokens}, ensure_ascii=False), encoding="utf-8")
    return len(tokens)


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare vocab", description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("index", nargs="+", type=Path, help="index files")
    args = ap.parse_args(argv)
    counts = Counter()
    for path in args.index:
        counts.update(count_file(path))
    print(f"{write(counts, args.out)} tokens -> {args.out}")
