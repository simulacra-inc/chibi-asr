"""asr-ja-bench v1.1 (third-intelligence/asr-ja-bench at a pinned revision) as evaluation sets. The benchmark holds no
audio or transcripts, only the upstream samples it uses, patches to their transcripts and hashes; its rebuild.py
remakes the audio and the transcripts from the upstream corpora and checks each transcript against its hash. This step
runs rebuild.py's own functions for each subset into <out> (<subset>.jsonl and audio/<subset>/<id>.flac, its form),
keeping every problem rather than the first ten it prints, and adds <out>/<subset>.npz (data.load_eval reads it; the
benchmark scores only the display text, so the kana targets are empty) and <out>/<subset>.summary.json.

Upstream, as rebuild.py takes them: --jsut jsut_ver1.1.zip, --jvnv jvnv_ver1.zip, --tedxjp10k the TEDxJP-10K_v1.1
folder reconstructed with laboroai/TEDxJP-10K's instructions; FLEURS and SpeechBSD come from the Hub (SpeechBSD is
gated). Needs ffmpeg on PATH; the benchmark's JSUT and JVNV audio is what ffmpeg 7.1's default resampler makes."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

from . import save_eval

REPO = "third-intelligence/asr-ja-bench"
REVISION = "e60cb55dedc9ffba954852dcc86f8c1210b95de0"
VERSION = "v1.1"
SUBSETS = ["jsut", "jvnv", "tedxjp10k", "fleurs", "speech-bsd"]


def checkout():
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION))


def rebuild_module(repo):
    spec = importlib.util.spec_from_file_location("asr_ja_bench_rebuild", repo / "rebuild.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # its dataclass looks itself up there
    spec.loader.exec_module(module)
    return module


def rebuild(subset, out, jsut=None, jvnv=None, tedxjp10k=None):
    """One subset -> its summary: samples listed and rebuilt, and the problems by kind."""
    import soundfile as sf
    repo = checkout()
    module = rebuild_module(repo)
    with open(repo / "data" / subset / "samples.jsonl", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    upstream = module.read_upstream(subset, argparse.Namespace(jsut=jsut, jvnv=jvnv, tedxjp10k=tedxjp10k))
    (out / "audio" / subset).mkdir(parents=True, exist_ok=True)
    rows, problems = module.rebuild_subset(subset, samples, upstream, out)
    with open(out / f"{subset}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    listed = {s["id"]: s["duration"] for s in samples}
    summary = {"benchmark": f"asr-ja-bench {VERSION}", "revision": REVISION, "subset": subset, "listed": len(samples),
               "rebuilt": len(rows), "not_found": [p.split(":")[0] for p in problems if p.endswith("not found upstream")],
               "hash_failures": [p for p in problems if not p.endswith("not found upstream")],
               "duration_off": [r["id"] for r in rows if abs(r["duration"] - listed[r["id"]]) > 0.01]}
    (out / f"{subset}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    save_eval(out / f"{subset}.npz", [(sf.read(out / r["audio"], dtype="int16")[0], r["id"], r["text"], "")
                                      for r in rows])
    return summary


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare asr-ja-bench", description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--subset", action="append", choices=SUBSETS, help="repeatable; all when left out")
    ap.add_argument("--jsut", type=Path)
    ap.add_argument("--jvnv", type=Path)
    ap.add_argument("--tedxjp10k", type=Path)
    args = ap.parse_args(argv)
    for subset in args.subset or SUBSETS:
        s = rebuild(subset, args.out, args.jsut, args.jvnv, args.tedxjp10k)
        print(f"{subset}: {s['rebuilt']} of {s['listed']} rebuilt, {len(s['not_found'])} not found, "
              f"{len(s['hash_failures'])} hash failures, {len(s['duration_off'])} durations off", flush=True)
