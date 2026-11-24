"""FLEURS ja_jp (google/fleurs, CC BY 4.0) test and dev -> evaluation npz <eval>/fleurs_<split>.npz, sorted by name.
Evaluation only."""
import argparse
import io
import tarfile
from pathlib import Path

from . import save_eval, to16k


def split(name, out, labeler):
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    tsv = hf_hub_download("google/fleurs", f"data/ja_jp/{name}.tsv", repo_type="dataset")
    text_of = {cols[1]: cols[2] for cols in (line.rstrip("\n").split("\t") for line in open(tsv, encoding="utf-8"))}
    archive = hf_hub_download("google/fleurs", f"data/ja_jp/audio/{name}.tar.gz", repo_type="dataset")
    items = []
    with tarfile.open(archive) as tar:
        for m in tar:
            key = m.name.split("/")[-1]
            if m.isfile() and key in text_of:
                target = labeler(text_of[key])
                if target:
                    wav, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                    items.append((to16k(wav, sr), key, text_of[key], target))
    items.sort(key=lambda x: x[1])
    save_eval(out, items)
    return len(items)


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare fleurs", description=__doc__)
    ap.add_argument("eval_dir", type=Path)
    args = ap.parse_args(argv)
    from ..text import Labeler
    labeler = Labeler()
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    for name in ("test", "dev"):
        print(f"fleurs {name}: {split(name, args.eval_dir / f'fleurs_{name}.npz', labeler)}", flush=True)
