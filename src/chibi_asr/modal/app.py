"""The prepare steps, training and evaluation on Modal, with everything on the volume chibi-asr (mounted at /vol).

    modal run --detach src/chibi_asr/modal/app.py::reazon         # ReazonSpeech v2: 4,096 tars (1.9 TB), index-all
    modal run --detach src/chibi_asr/modal/app.py::whisper        # the Whisper transcripts' text
    modal run --detach src/chibi_asr/modal/app.py::captions       # index-wcer15
    modal run --detach src/chibi_asr/modal/app.py::common_voice   # Common Voice 17 and FLEURS
    modal run src/chibi_asr/modal/app.py::vocab                   # the display vocabulary
    modal run --detach src/chibi_asr/modal/app.py::train --name final
    modal run src/chibi_asr/modal/app.py::evaluate --checkpoint /vol/runs/final/40000 --tag final
    modal run src/chibi_asr/modal/app.py::asr_ja_bench              # asr-ja-bench v1.1 into /vol/eval/asr-ja-bench-v1.1
    modal run src/chibi_asr/modal/app.py::evaluate --checkpoint /vol/runs/final/40000 --tag final --asr-ja-bench

Each step skips work already on the volume, so a stopped step runs again. The ReazonSpeech and Whisper steps need the
Modal secret "huggingface" (HF_TOKEN). The JSUT set is made locally (chibi-asr prepare jsut) and put at
/vol/eval/jsut500.npz; for asr-ja-bench, jsut_ver1.1.zip, jvnv_ver1.zip and
TEDxJP-10K_v1.1 (reconstructed with laboroai/TEDxJP-10K's instructions) are put in /vol/eval/asr-ja-bench-v1.1/upstream/. The text pairs, Wikipedia sentences with their spec v3 readings, are expected in
/vol/text/pseudo/*.jsonl.gz.
"""
import json
import os
from pathlib import Path

import modal

GPUS = 4
MEM = 327680                  # MiB; the whole index (22 million rows) takes about 30 GiB to read
REAZON = Path("/vol/reazon")
BENCH = Path("/vol/eval/asr-ja-bench-v1.1")

app = modal.App("chibi-asr")
volume = modal.Volume.from_name("chibi-asr", create_if_missing=True)
hf = [modal.Secret.from_name("huggingface")]
labels = (modal.Image.debian_slim(python_version="3.11")
          .pip_install("numpy<3", "scipy", "soundfile>=0.12,<1", "haqumei==0.12.4", "huggingface_hub")
          .env({"PYTHONUNBUFFERED": "1"}).add_local_python_source("chibi_asr"))
whisper_image = (modal.Image.debian_slim(python_version="3.11")
                 .pip_install("pyarrow>=15", "requests", "huggingface_hub", "transformers>=4.50,<5", "tokenizers",
                              "rapidfuzz>=3", "numpy<3")
                 .env({"PYTHONUNBUFFERED": "1"})
                 .run_commands("python -c \"from transformers import WhisperTokenizerFast; "
                               "WhisperTokenizerFast.from_pretrained('openai/whisper-large-v3')\"")
                 .add_local_python_source("chibi_asr"))
# Debian 13 for ffmpeg 7.1, whose default resampler makes asr-ja-bench's JSUT and JVNV audio.
bench_image = (modal.Image.from_registry("python:3.11-slim-trixie").apt_install("ffmpeg")
               .pip_install("numpy<3", "soundfile>=0.12,<1", "pyarrow>=15", "huggingface_hub")
               .env({"PYTHONUNBUFFERED": "1"}).add_local_python_source("chibi_asr"))
# torch 2.10.0 trained the released model.
torch_base = (modal.Image.debian_slim(python_version="3.11")
              .pip_install("torch==2.10.0", "numpy<3", "safetensors>=0.4", "soundfile>=0.12,<1")
              .env({"PYTHONUNBUFFERED": "1"}))
torch_image = torch_base.add_local_python_source("chibi_asr")
# jacer 1.2.0, as pyproject's bench group pins it.
eval_image = (torch_base.apt_install("git")
              .pip_install("jacer @ git+https://github.com/third-intelligence/jacer@b861959fe0a8f67f47c848d19c1a9cb8a32e1c2e")
              .add_local_python_source("chibi_asr"))


@app.function(image=labels, volumes={"/vol": volume}, timeout=6 * 3600, cpu=2, memory=4096, max_containers=48,
              secrets=hf)
def reazon_tars(ids: list):
    from chibi_asr.prepare import reazon
    from chibi_asr.text import Labeler
    labeler, out = Labeler(), []
    for i in ids:
        try:
            out.append((i, *reazon.tar(i, REAZON, labeler, os.environ["HF_TOKEN"])))
            volume.commit()
        except Exception as e:      # one bad tar does not stop the rest; it is left for the next run
            print(f"{i:03x}: {e!r}", flush=True)
            (REAZON / "data" / f"{i:03x}.tar").unlink(missing_ok=True)
            out.append((i, 0, -1))
    return out


@app.function(image=labels, volumes={"/vol": volume}, timeout=24 * 3600, secrets=hf)
def reazon_all():
    from chibi_asr.prepare import reazon
    if not (REAZON / "tsv-all" / f"{reazon.N_TARS - 1:03x}.tsv").exists():
        reazon.split_tsv(REAZON)
        volume.commit()
    ids = reazon.missing(REAZON)
    parts = max(1, len(ids) // 8)
    done = rows = failed = 0
    for results in reazon_tars.map([ids[k::parts] for k in range(parts)], order_outputs=False):
        for _, n, bad in results:
            done, rows, failed = done + 1, rows + n, failed + (bad < 0)
        print(f"{done}/{len(ids)} tars, {rows:,} rows, {failed} failed (run again to retry)", flush=True)


@app.local_entrypoint()
def reazon():
    print(f"spawned: {reazon_all.spawn().object_id}")


@app.function(image=whisper_image, volumes={"/vol": volume}, cpu=2, memory=4096, timeout=1800, retries=2,
              max_containers=48, secrets=hf)
def whisper_file(path: str):
    from chibi_asr.prepare import whisper
    out = whisper.output(Path("/vol/whisper/raw"), path)
    if out.exists():
        return 0
    n = whisper.fetch_file(path, out, os.environ["HF_TOKEN"])
    volume.commit()
    return n


@app.function(image=whisper_image, volumes={"/vol": volume}, timeout=8 * 3600, secrets=hf)
def whisper_all():
    from chibi_asr.prepare import whisper
    files = whisper.files()
    done = rows = failed = 0
    for result in whisper_file.map(files, order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            failed += 1
            print(f"failed: {result!r}"[:300], flush=True)
            continue
        done, rows = done + 1, rows + result
        if done % 100 == 0:
            print(f"{done}/{len(files)} files, {rows:,} new rows, {failed} failed", flush=True)
    print(f"finished: {done} files, {rows:,} new rows, {failed} failed (run again to retry)", flush=True)


@app.local_entrypoint()
def whisper():
    print(f"spawned: {whisper_all.spawn().object_id}")


@app.function(image=whisper_image, volumes={"/vol": volume}, cpu=2, memory=4096, timeout=1800, max_containers=64)
def disagreement(path: str):
    from chibi_asr.prepare.captions import disagreement as rates
    return rates(path)


@app.function(image=whisper_image, volumes={"/vol": volume}, cpu=8, memory=65536, timeout=4 * 3600)
def captions_all():
    from chibi_asr.prepare import captions
    rate = {}
    for pairs in disagreement.map(sorted(str(p) for p in Path("/vol/whisper/raw").rglob("*.jsonl.gz")),
                                  order_outputs=False):
        rate.update(pairs)
    print(captions.select(rate, REAZON / "index-all", REAZON / "index-wcer15"), flush=True)
    volume.commit()


@app.local_entrypoint()
def captions():
    print(f"spawned: {captions_all.spawn().object_id}")


@app.function(image=labels, volumes={"/vol": volume}, timeout=4 * 3600, cpu=8, memory=16384, max_containers=10)
def cv_tar(split: str, name: str):
    from chibi_asr.prepare import common_voice
    from chibi_asr.text import Labeler
    out = common_voice.tar(split, name, Path("/vol/cv17"), Path("/vol/eval"), Labeler())
    volume.commit()
    return out


@app.function(image=labels, volumes={"/vol": volume}, timeout=6 * 3600, cpu=4, memory=8192)
def common_voice_all():
    from chibi_asr.prepare import common_voice, fleurs
    from chibi_asr.text import Labeler
    Path("/vol/eval").mkdir(exist_ok=True)
    for name in ("test", "dev"):
        print(f"fleurs {name}: {fleurs.split(name, f'/vol/eval/fleurs_{name}.npz', Labeler())}", flush=True)
    volume.commit()
    jobs = [(split, name) for split, names in common_voice.TARS.items() for name in names]
    for out_name, n, failed in cv_tar.starmap(jobs, order_outputs=False):
        print(f"cv {out_name}: {n} clips, {failed} left out", flush=True)


@app.local_entrypoint()
def common_voice():
    print(f"spawned: {common_voice_all.spawn().object_id}")


@app.function(image=labels, volumes={"/vol": volume}, timeout=3600, cpu=16, memory=32768)
def vocab_build():
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor

    from chibi_asr.prepare import vocab
    files = sorted((REAZON / "index-all").glob("*.jsonl"))
    files += sorted(Path("/vol/cv17/index").glob("train_*.jsonl")) + sorted(Path("/vol/cv17/index").glob("other_*.jsonl"))
    counts = Counter()
    with ProcessPoolExecutor(16) as pool:
        for c in pool.map(vocab.count_file, files, chunksize=8):
            counts.update(c)
    n = vocab.write(counts, Path("/vol/vocab/display_vocab.json"))
    volume.commit()
    return n


@app.local_entrypoint()
def vocab():
    print(f"{vocab_build.remote()} display tokens")


DATA_ARGS = ["--index", "/vol/reazon/index-wcer15", "--tars", "/vol/reazon/data",
             "--mix", "/vol/cv17/index/train_*.jsonl,/vol/cv17/index/other_*.jsonl:/vol/cv17/data:0.1",
             "--text-data", "/vol/text/pseudo/*.jsonl.gz", "--text-vocab", "/vol/vocab/display_vocab.json",
             "--eval", "fleurs_dev=/vol/eval/fleurs_dev.npz", "--eval", "cv_dev=/vol/eval/cv_dev.npz",
             "--eval", "jsut=/vol/eval/jsut500.npz"]


@app.function(image=torch_image, gpu=f"H100:{GPUS}", cpu=48, memory=MEM, timeout=24 * 3600, volumes={"/vol": volume})
def train_run(name: str, commit: str):
    import subprocess
    import time

    from chibi_asr import config as C
    Path("/tmp/credits.json").write_text(json.dumps(C.DATA, ensure_ascii=False))
    command = ["torchrun", "--standalone", f"--nproc_per_node={GPUS}", "-m", "chibi_asr.cli", "train", *DATA_ARGS,
               "--out", f"/vol/runs/{name}", "--name", name, "--credits", "/tmp/credits.json"]
    process = subprocess.Popen(command, env={**os.environ, "CHIBI_ASR_COMMIT": commit})
    while process.poll() is None:
        time.sleep(120)
        volume.commit()               # keeps resume.pt and train.log on the volume as the run goes
    volume.commit()
    if process.returncode:
        raise RuntimeError(f"training exited with {process.returncode}")


@app.local_entrypoint()
def train(name: str):
    """Spawned, so the run goes on when this machine disconnects; the same name continues a stopped run."""
    from chibi_asr import config as C
    print(f"spawned {name}: {train_run.spawn(name, C.source()['commit']).object_id}")


@app.function(image=eval_image, gpu="L40S", cpu=8, memory=32768, timeout=8 * 3600, volumes={"/vol": volume})
def evaluate_run(checkpoint: str, tag: str, bench: bool):
    from chibi_asr import evaluate as E
    if bench:
        from chibi_asr.prepare.asr_ja_bench import SUBSETS
        args = [checkpoint, "--out", f"/vol/compare/{tag}/asr-ja-bench-v1.1"]
        for name in SUBSETS:
            args += ["--bench", f"{name}={BENCH / name}.npz"]
    else:
        args = [checkpoint, "--out", f"/vol/compare/{tag}", "--test", "jsut=/vol/eval/jsut500.npz"]
        for name in ("fleurs", "cv"):
            args += ["--test", f"{name}=/vol/eval/{name}_test.npz", "--dev", f"{name}=/vol/eval/{name}_dev.npz"]
    scores = E.main(args)
    volume.commit()
    return scores


@app.local_entrypoint()
def evaluate(checkpoint: str, tag: str, asr_ja_bench: bool = False):
    """Transcribes the test and dev sets into /vol/compare/<tag>, choosing w_ctc and b_len on dev; with
    --asr-ja-bench, the five subsets of asr-ja-bench v1.1 with the checkpoint's own w_ctc and b_len, scored with jacer."""
    from chibi_asr.evaluate import show, show_bench
    scores = evaluate_run.remote(checkpoint, tag, asr_ja_bench)
    if asr_ja_bench:
        print(show_bench(scores["asr-ja-bench"]))
    else:
        for name, s in scores.items():
            print(show(name, s))


@app.function(image=bench_image, volumes={"/vol": volume}, cpu=8, memory=32768, timeout=6 * 3600, secrets=hf)
def bench_rebuild(subsets: list):
    from chibi_asr.prepare import asr_ja_bench
    sources = {"jsut": BENCH / "upstream" / "jsut_ver1.1.zip", "jvnv": BENCH / "upstream" / "jvnv_ver1.zip",
               "tedxjp10k": BENCH / "upstream" / "TEDxJP-10K_v1.1"}
    summaries = []
    for subset in subsets:
        summaries.append(asr_ja_bench.rebuild(subset, BENCH, **sources))
        volume.commit()
    return summaries


@app.local_entrypoint()
def asr_ja_bench(subsets: str = "jsut,jvnv,tedxjp10k,fleurs,speech-bsd"):
    """Upstream corpora are expected in /vol/eval/asr-ja-bench-v1.1/upstream/: jsut_ver1.1.zip, jvnv_ver1.zip and
    TEDxJP-10K_v1.1 (reconstructed with laboroai/TEDxJP-10K's instructions); FLEURS and SpeechBSD come from the Hub."""
    for s in bench_rebuild.remote(subsets.split(",")):
        print(f"{s['subset']}: {s['rebuilt']} of {s['listed']} rebuilt, {len(s['not_found'])} not found, "
              f"{len(s['hash_failures'])} hash failures, {len(s['duration_off'])} durations off")
