"""A checkpoint: a folder with `config.json` (every constant the computation uses) and `model.safetensors` (float32,
under the names model.py gives). Reading refuses a missing or unknown key; nothing is filled in from a default."""
import dataclasses
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

FORMAT = 2
MODEL = "chibi-asr"
LICENSE = "Apache-2.0"
REPOSITORY = "https://github.com/simulacra-inc/chibi-asr"

# What the released model was trained and evaluated on.
DATA = [
    {"name": "ReazonSpeech v2 (all, about 35,000 hours)",
     "source": "https://huggingface.co/datasets/reazon-research/reazonspeech",
     "license": "used under Article 30-4 of the Japanese Copyright Act; neither audio nor data redistributed",
     "use": "training audio; the last 10,000 steps only the 23,272 hours whose captions agree with Whisper large-v3"},
    {"name": "japanese-asr/whisper_transcriptions.reazonspeech.all",
     "source": "https://huggingface.co/datasets/japanese-asr/whisper_transcriptions.reazonspeech.all",
     "license": "no terms stated on the dataset card",
     "use": "only to select ReazonSpeech captions; not used as labels"},
    {"name": "Common Voice 17.0, Japanese train and other", "source": "https://commonvoice.mozilla.org/",
     "license": "CC0-1.0", "use": "training audio, 10% of batches"},
    {"name": "Japanese Wikipedia", "source": "https://huggingface.co/datasets/wikimedia/wikipedia (20231101.ja)",
     "license": "CC BY-SA 4.0", "use": "text injection: 12.25 million sentences with their Haqumei readings"},
    {"name": "Haqumei 0.12.4", "source": "https://github.com/o24s/haqumei", "license": "Apache-2.0",
     "use": "the readings of the kana labels"},
    {"name": "FLEURS ja_jp, Common Voice 17.0 Japanese dev and test, JSUT basic5000",
     "source": "https://huggingface.co/datasets/google/fleurs, https://commonvoice.mozilla.org/, "
               "https://sites.google.com/site/shinnosuketakamichi/publication/jsut",
     "license": "CC BY 4.0, CC0-1.0, JSUT's terms", "use": "evaluation only; w_ctc and b_len were chosen on the dev sets"},
]


@dataclass(frozen=True)
class Audio:
    sample_rate: int
    n_fft: int
    hop: int
    window: int
    n_mels: int
    f_min: float
    f_max: float
    log_floor: float


@dataclass(frozen=True)
class Network:
    d: int
    heads: int
    ff: int
    kernel: int
    subsample_channels: int
    encoder_layers: int
    decoder_layers: int
    rope_base: float
    norm_eps: float


@dataclass(frozen=True)
class Stream:
    chunk: int
    left: int


@dataclass(frozen=True)
class Decoding:
    pad: float
    beam: int
    length_ratio: float
    min_length: int
    ctc_beam: int
    ctc_top: int
    blank_skip: float
    w_ctc: float
    b_len: float
    unaligned_ctc: float


@dataclass(frozen=True)
class Config:
    format: int
    model: str
    name: str
    version: str
    license: str
    source: dict
    data: list
    audio: Audio
    network: Network
    kana_tokens: list
    text_tokens: list
    unknown: str
    stream: Stream
    decoding: Decoding

    @property
    def text_shown(self):
        """How each display token is written: the blank as nothing, <unk> as `unknown`."""
        return ["", self.unknown] + list(self.text_tokens[2:])


PARTS = {"audio": Audio, "network": Network, "stream": Stream, "decoding": Decoding}

# The constants of the released model (qk-wcer15); training starts from these.
AUDIO = Audio(sample_rate=16000, n_fft=512, hop=160, window=400, n_mels=80, f_min=20.0, f_max=8000.0, log_floor=1e-6)
STREAM = Stream(chunk=16, left=4)
# pad: seconds of silence recognize adds before and after the audio, chosen on the dev sets (see infer.recognize).
DECODING = Decoding(pad=0.5, beam=4, length_ratio=0.4, min_length=10, ctc_beam=8, ctc_top=8, blank_skip=0.999,
                    w_ctc=0.7, b_len=-0.5, unaligned_ctc=-1e9)


def from_dict(d):
    fields = {f.name for f in dataclasses.fields(Config)}
    if set(d) != fields:
        raise ValueError(f"config.json: missing {sorted(fields - set(d))}, unknown {sorted(set(d) - fields)}")
    if d["format"] != FORMAT or d["model"] != MODEL:
        raise ValueError(f"config.json is {d['model']} format {d['format']}; this package reads {MODEL} format {FORMAT}")
    parts = {}
    for key, cls in PARTS.items():
        names = {f.name for f in dataclasses.fields(cls)}
        if set(d[key]) != names:
            raise ValueError(f"config.json {key}: missing {sorted(names - set(d[key]))}, "
                             f"unknown {sorted(set(d[key]) - names)}")
        parts[key] = cls(**d[key])
    return Config(**{**d, **parts})


def to_dict(config):
    return dataclasses.asdict(config)


def source(converted_from=None):
    """This repository and the commit the code is at (+dirty when tracked files differ from it). On Modal, where the
    checkout has no .git, the commit comes from CHIBI_ASR_COMMIT."""
    commit = os.environ.get("CHIBI_ASR_COMMIT")
    if not commit:
        root = Path(__file__).resolve().parents[2]
        git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout
        commit = git("rev-parse", "HEAD").strip() + ("+dirty" if git("status", "--porcelain", "-uno").strip() else "")
    out = {"repository": REPOSITORY, "commit": commit}
    if converted_from:
        out["converted_from"] = converted_from
    return out


def read(folder):
    """Checkpoint folder -> (Config, state dict of float32 tensors)."""
    from safetensors.torch import load_file
    folder = Path(folder)
    config = from_dict(json.loads((folder / "config.json").read_text(encoding="utf-8")))
    return config, load_file(folder / "model.safetensors")


def write(folder, config, state):
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().contiguous() for k, v in state.items()}
    save_file(state, folder / "model.safetensors", metadata={"format": str(config.format)})
    (folder / "config.json").write_text(json.dumps(to_dict(config), ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
