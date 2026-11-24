"""JSUT basic5000: every tenth sentence (500 of 5,000) -> an evaluation npz. Evaluation only."""
import argparse
from pathlib import Path

from . import save_eval, to16k


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare jsut", description=__doc__)
    ap.add_argument("basic5000", type=Path, help="jsut_ver1.1/basic5000")
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    import soundfile as sf

    from ..text import Labeler
    labeler = Labeler()
    lines = (args.basic5000 / "transcript_utf8.txt").read_text(encoding="utf-8").splitlines()
    items = []
    for line in lines[::10]:
        name, text = line.split(":", 1)
        target = labeler(text)
        if target is not None:
            wav, sr = sf.read(args.basic5000 / "wav" / f"{name}.wav", dtype="float32")
            items.append((to16k(wav, sr), name, text, target))
    save_eval(args.out, items)
    print(f"{len(items)} sentences -> {args.out}")
