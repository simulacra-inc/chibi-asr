"""chibi-asr recognize | prepare <step> | train | evaluate | checkpoint; each with --help."""
import argparse
import importlib
import sys
from pathlib import Path


def read_wav(path):
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32")
    if sr != 16000 or wav.ndim != 1:
        raise ValueError(f"{path}: {sr} Hz, {wav.ndim} channels; chibi-asr reads 16 kHz mono")
    return wav


def main(argv=None):
    from .prepare import STEPS
    argv = sys.argv[1:] if argv is None else argv
    # These take their own arguments; argparse's REMAINDER refuses a first argument that looks like an option.
    if argv[:1] in (["train"], ["evaluate"]):
        importlib.import_module(f".{argv[0]}", __package__).main(argv[1:])
        return
    if argv[:1] == ["prepare"] and argv[1:2] and argv[1] in STEPS:
        importlib.import_module(f".prepare.{argv[1].replace('-', '_')}", __package__).main(argv[2:])
        return
    ap = argparse.ArgumentParser(prog="chibi-asr")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("recognize", help="transcribe 16 kHz mono audio files: display text, then the reading")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("audio", nargs="+", type=Path)
    p = sub.add_parser("prepare", help="make data from a raw source", add_help=False)
    p.add_argument("step", choices=STEPS)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    for name, text in (("train", "train in one run"), ("evaluate", "error rates of a checkpoint")):
        sub.add_parser(name, help=text, add_help=False).add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("checkpoint", help="the EMA weights of a training's resume.pt as a checkpoint folder")
    p.add_argument("resume", type=Path)
    p.add_argument("folder", type=Path)
    args = ap.parse_args(argv)
    if args.command == "recognize":
        from .infer import load
        rec = load(args.checkpoint)
        for path in args.audio:
            r = rec.recognize(read_wav(path))
            print(f"{path}\t{r.text}\t{r.kana}")
    elif args.command == "checkpoint":
        from .train import checkpoint
        checkpoint(args.resume, args.folder)


if __name__ == "__main__":      # torchrun starts training this way on Modal, where the package is not installed
    main()
