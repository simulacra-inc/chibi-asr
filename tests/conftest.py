import pytest
import torch

from chibi_asr import config as C
from chibi_asr.infer import load
from chibi_asr.model import ChibiASR
from chibi_asr.text import KANA_TOKENS


def tiny_config(text_tokens=("<blank>", "<unk>", "あ", "い", "う", "。")):
    network = C.Network(d=32, heads=2, ff=64, kernel=5, subsample_channels=8, encoder_layers=2, decoder_layers=1,
                        rope_base=10000.0, norm_eps=1e-5)
    return C.Config(format=C.FORMAT, model=C.MODEL, name="tiny", version="2026-11-23", license=C.LICENSE,
                    source={"repository": C.REPOSITORY, "commit": "test"}, data=[], audio=C.AUDIO, network=network,
                    kana_tokens=KANA_TOKENS, text_tokens=list(text_tokens), unknown="□", stream=C.STREAM,
                    decoding=C.DECODING)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A randomly initialised tiny checkpoint, loaded."""
    torch.manual_seed(0)
    config = tiny_config()
    folder = tmp_path_factory.mktemp("tiny")
    C.write(folder, config, ChibiASR(config).state_dict())
    return load(folder)
