import json

import pytest
import torch

from chibi_asr import config as C


def test_checkpoint_round_trip_and_refusals(tiny, tmp_path):
    C.write(tmp_path, tiny.config, tiny.model.state_dict())
    config, state = C.read(tmp_path)
    assert config == tiny.config
    assert all(torch.equal(state[k], v) for k, v in tiny.model.state_dict().items())
    d = json.loads((tmp_path / "config.json").read_text())
    for broken in ({k: v for k, v in d.items() if k != "unknown"},
                   {**d, "extra": 1},
                   {**d, "decoding": {k: v for k, v in d["decoding"].items() if k != "w_ctc"}}):
        with pytest.raises(ValueError):
            C.from_dict(broken)
