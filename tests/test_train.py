"""A tiny training run on synthetic data in the real forms: index and FLAC tar, text pairs, vocabulary, eval npz."""
import gzip
import io
import json
import tarfile

import numpy as np
import soundfile as sf

from chibi_asr import load
from chibi_asr.cli import main
from chibi_asr.text import display_target

UTTERANCES = [("あいう。", "アイウ"), ("いいえ、そう？", "イイエ_ソー？"), ("うえ。", "ウエ")]


def tone(seconds, hz):
    t = np.arange(int(16000 * seconds)) / 16000
    return (np.sin(2 * np.pi * hz * t) * 8000).astype(np.int16)


def make_data(root):
    (root / "index").mkdir()
    (root / "tars").mkdir()
    rows = []
    with tarfile.open(root / "tars" / "000.tar", "w") as tar:
        for k in range(12):
            text, target = UTTERANCES[k % 3]
            buf = io.BytesIO()
            wav = tone(1 + 0.1 * k, 200 + 50 * k)
            sf.write(buf, wav, 16000, format="FLAC")
            info = tarfile.TarInfo(f"u{k}.flac")
            info.size = len(buf.getvalue())
            tar.addfile(info, io.BytesIO(buf.getvalue()))
            rows.append({"name": f"u{k}", "tar": "000", "size": info.size, "samples": len(wav), "text": text,
                         "target": target})
    with tarfile.open(root / "tars" / "000.tar") as tar:
        offsets = {m.name: m.offset_data for m in tar}
    (root / "index" / "000.jsonl").write_text(
        "".join(json.dumps({**r, "offset": offsets[r["name"] + ".flac"]}, ensure_ascii=False) + "\n" for r in rows))
    (root / "pairs").mkdir()
    with gzip.open(root / "pairs" / "part-0.jsonl.gz", "wt", encoding="utf-8") as f:
        for text, reading in [("あい。", "ア'イ"), ("うえ?", "ウ'エ"), ("いう", "イ'ウ")]:
            f.write(json.dumps({"text": text, "target": reading}, ensure_ascii=False) + "\n")
    chars = sorted({c for t, _ in UTTERANCES for c in display_target(t)} | set("？"))
    (root / "vocab.json").write_text(json.dumps({"tokens": ["<blank>", "<unk>"] + chars}, ensure_ascii=False))
    (root / "credits.json").write_text(json.dumps([{"name": "synthetic tones", "use": "smoke test"}]))
    waves = [tone(1.2, 300), tone(0.8, 500)]
    np.savez(root / "eval.npz", wav=np.concatenate(waves), off=np.cumsum([0] + [len(w) for w in waves]),
             text=np.array(["あいう。", "うえ。"]), target=np.array(["アイウ", "ウエ"]))


def test_training_runs_resumes_and_its_checkpoints_load(tmp_path):
    make_data(tmp_path)
    out = tmp_path / "run"
    args = ["--out", str(out), "--name", "smoke", "--credits", str(tmp_path / "credits.json"),
            "--index", str(tmp_path / "index"), "--tars", str(tmp_path / "tars"),
            "--text-data", str(tmp_path / "pairs"), "--text-vocab", str(tmp_path / "vocab.json"),
            "--eval", f"tones={tmp_path / 'eval.npz'}", "--d", "32", "--layers", "2", "--heads", "2", "--ff", "64",
            "--kernel", "5", "--channels", "8", "--dec-layers", "1", "--batch-seconds", "4", "--workers", "0",
            "--text-kana-budget", "20", "--eval-every", "4", "--save-every", "2"]
    main(["train", *args, "--steps", "4"])
    main(["train", *args, "--steps", "6"])
    log = (out / "train.log").read_text()
    assert "resumed from" in log and "eval step 6 " in log
    main(["checkpoint", str(out / "resume.pt"), str(tmp_path / "kept")])
    for folder in (out / "4", out / "6", tmp_path / "kept"):
        rec = load(folder)
        assert rec.config.name == "smoke" and rec.config.data == [{"name": "synthetic tones", "use": "smoke test"}]
        r = rec.recognize(tone(1.0, 250).astype(np.float32) / 32768)
        assert r.frames > 0 and r.candidates
