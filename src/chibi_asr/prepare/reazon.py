"""ReazonSpeech v2, all 4,096 tars (1.9 TB), kept as FLAC: <root>/data/<xxx>.tar and the index <root>/index-all/<xxx>.jsonl.
Every FLAC is decoded once; those that do not decode (about 1 in 30,000) or are not 16 kHz mono, and those whose
caption Haqumei cannot read, are left out. The tars come from a Hugging Face clone behind the dataset's terms (HF_TOKEN); the
distributor gives about 1.4 MB/s. Used under Article 30-4 of the Japanese Copyright Act."""
import argparse
import io
import os
import tarfile
from collections import defaultdict
from pathlib import Path

from . import fetch, write_lines

TSV = "https://corpus.reazon-research.org/reazonspeech-v2/tsv/all.tsv"
TARS = "https://huggingface.co/datasets/litagin/reazon-speech-v2-clone/resolve/main/data/"
N_TARS = 4096


def split_tsv(root):
    """all.tsv (1.3 GB) -> <root>/tsv-all/<xxx>.tsv, one per tar (the file name's part before /)."""
    path = root / "all.tsv"
    if not path.exists():
        fetch(TSV, path)
    parts = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts[line.split("/", 1)[0]].append(line)
    (root / "tsv-all").mkdir(parents=True, exist_ok=True)
    for prefix, lines in parts.items():
        (root / "tsv-all" / f"{prefix}.tsv").write_text("".join(lines), encoding="utf-8")


def missing(root):
    return [i for i in range(N_TARS) if not (root / "index-all" / f"{i:03x}.jsonl").exists()]


def index_tar(name, tar_path, tsv_path, labeler):
    """A tar -> (index rows, utterances left out)."""
    import soundfile as sf
    texts = dict(line.rstrip("\n").split("\t") for line in open(tsv_path, encoding="utf-8"))
    rows, failed = [], 0
    with tarfile.open(tar_path) as tar, open(tar_path, "rb") as raw:
        for m in tar:
            key = m.name.lstrip("./")
            if not m.isfile() or key not in texts:
                continue
            raw.seek(m.offset_data)
            try:
                wav, sr = sf.read(io.BytesIO(raw.read(m.size)), dtype="int16")
            except Exception:
                failed += 1
                continue
            target = labeler(texts[key])
            if not target or sr != 16000 or wav.ndim != 1:
                failed += 1
                continue
            rows.append({"name": key, "tar": name, "offset": m.offset_data, "size": m.size, "samples": len(wav),
                         "text": texts[key], "target": target})
    return rows, failed


def tar(i, root, labeler, token):
    """Fetch and index tar number i -> (rows, left out)."""
    name = f"{i:03x}"
    path = root / "data" / f"{name}.tar"
    if not path.exists():
        fetch(TARS + f"{name}.tar", path, token)
    rows, failed = index_tar(name, path, root / "tsv-all" / f"{name}.tsv", labeler)
    (root / "index-all").mkdir(parents=True, exist_ok=True)
    write_lines(root / "index-all" / f"{name}.jsonl", rows)
    return len(rows), failed


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare reazon", description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args(argv)
    from ..text import Labeler
    if not (args.root / "tsv-all" / f"{N_TARS - 1:03x}.tsv").exists():
        split_tsv(args.root)
    labeler = Labeler()
    for i in missing(args.root):
        print(f"{i:03x}: {tar(i, args.root, labeler, os.environ['HF_TOKEN'])}", flush=True)
