"""Steps that make, from the raw sources, the data in the forms data.py reads. Each module is one step, run as
`chibi-asr prepare <step>`; modal/app.py runs the long ones on Modal, on the volume."""
import json
import shutil
import time
import urllib.request

STEPS = ["reazon", "whisper", "captions", "common-voice", "fleurs", "jsut", "vocab", "asr-ja-bench"]


def fetch(url, path, token=None, tries=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r, \
                    open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
            part.rename(path)
            return
        except Exception as e:
            print(f"{url}: {e!r}; retry {k + 1}", flush=True)
            time.sleep(30 * (k + 1))
    raise RuntimeError(f"failed to fetch {url}")


def to16k(wav, sr):
    """Float audio at any rate, mono or not -> 16 kHz mono int16."""
    from math import gcd

    import numpy as np
    from scipy.signal import resample_poly
    if wav.ndim > 1:
        wav = wav.mean(1)
    if sr != 16000:
        g = gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g)
    return np.clip(wav * 32768, -32768, 32767).astype(np.int16)


def save_eval(path, items):
    """[(int16 audio, name, text, kana target)] -> an evaluation npz (data.load_eval reads it)."""
    import numpy as np
    waves = [w for w, *_ in items]
    np.savez(path, wav=np.concatenate(waves), off=np.cumsum([0] + [len(w) for w in waves]),
             name=np.array([n for _, n, _, _ in items]), text=np.array([t for *_, t, _ in items]),
             target=np.array([y for *_, y in items]))


def write_lines(path, rows):
    """Index rows -> a JSON lines file, written whole or not at all."""
    part = path.with_suffix(".part")
    with open(part, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    part.rename(path)
