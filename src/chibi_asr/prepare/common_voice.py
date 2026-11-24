"""Common Voice 17.0 Japanese (CC0) from the Hugging Face copy fsicoli/common_voice_17_0 (Mozilla moved the official
release to the Mozilla Data Collective): MP3 to 16 kHz FLAC tars <root>/data/<split>_<k>.tar with the index
<root>/index/<split>_<k>.jsonl, and dev and test also as evaluation npz <eval>/cv_<split>.npz. `other` (not yet
validated) drops clips whose sentence is in dev or test and clips with as many down votes as up votes."""
import argparse
import io
import tarfile
from pathlib import Path

from . import save_eval, to16k, write_lines

REPO = "fsicoli/common_voice_17_0"
TARS = {"train": ["ja_train_0"], "dev": ["ja_dev_0"], "test": ["ja_test_0"], "other": [f"ja_other_{k}" for k in range(7)]}


def rows_of(split):
    from huggingface_hub import hf_hub_download
    lines = open(hf_hub_download(REPO, f"transcript/ja/{split}.tsv", repo_type="dataset"), encoding="utf-8").read()
    lines = lines.splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, line.split("\t"))) for line in lines[1:]]


def decode16k(data):
    import soundfile as sf
    wav, sr = sf.read(io.BytesIO(data), dtype="float32")
    return to16k(wav, sr)


def tar(split, name, root, eval_dir, labeler):
    """One tar of the copy -> (output name, clips kept, clips left out)."""
    from concurrent.futures import ProcessPoolExecutor

    import soundfile as sf
    from huggingface_hub import hf_hub_download
    rows = {r["path"]: r for r in rows_of(split)}
    if split == "other":
        held = {r["sentence"] for s in ("dev", "test") for r in rows_of(s)}
        rows = {k: r for k, r in rows.items() if r["sentence"] not in held
                and int(r["down_votes"] or 0) < max(1, int(r["up_votes"] or 0))}
    archive = hf_hub_download(REPO, f"audio/ja/{split}/{name}.tar", repo_type="dataset")
    with tarfile.open(archive) as source:
        members = [(m.name.split("/")[-1], source.extractfile(m).read()) for m in source
                   if m.isfile() and m.name.split("/")[-1] in rows]
    with ProcessPoolExecutor(8) as pool:
        waves = list(pool.map(decode16k, [b for _, b in members], chunksize=64))
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "index").mkdir(parents=True, exist_ok=True)
    out_name = f"{split}_{name.rsplit('_', 1)[1]}"
    index, items, failed = [], [], 0
    tar_path = root / "data" / f"{out_name}.tar"
    with tarfile.open(tar_path, "w") as out:
        for (key, _), wav in zip(members, waves):
            text = rows[key]["sentence"]
            target = labeler(text)
            if not target or len(wav) < 1600:
                failed += 1
                continue
            buf = io.BytesIO()
            sf.write(buf, wav, 16000, format="FLAC")
            info = tarfile.TarInfo(key.replace(".mp3", ".flac"))
            info.size = len(buf.getvalue())
            out.addfile(info, io.BytesIO(buf.getvalue()))
            index.append({"name": f"cv/{key}", "tar": out_name, "size": info.size, "samples": len(wav), "text": text,
                          "target": target, "member": info.name})
            if split in ("dev", "test"):
                items.append((wav, key, text, target))
    with tarfile.open(tar_path) as written:
        offsets = {m.name: m.offset_data for m in written}
    for r in index:
        r["offset"] = offsets[r.pop("member")]
    write_lines(root / "index" / f"{out_name}.jsonl", index)
    if items:
        save_eval(eval_dir / f"cv_{split}.npz", items)
    return out_name, len(index), failed


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare common-voice", description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("eval_dir", type=Path)
    args = ap.parse_args(argv)
    from ..text import Labeler
    labeler = Labeler()
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    for split, names in TARS.items():
        for name in names:
            print(tar(split, name, args.root, args.eval_dir, labeler), flush=True)
