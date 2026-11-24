# AGENTS.md

chibi-asr is a small Japanese speech recognizer: 16 kHz audio to its reading in kana and its display text. It trains the
model and gives simulacra-inc/chibi-runtime checkpoints and the Python package that is the reference for what the model
computes; chibi-runtime converts the checkpoints to GGUF and runs them in the browser. Nothing of GGUF, wasm or the
browser belongs here.

## Layout

- `src/chibi_asr/`: `config.py` holds the checkpoint's settings and reads and writes a checkpoint folder, `model.py` the
  network, `infer.py` `load(folder)` and the computation from samples to the reading and the display text, stage by
  stage, which chibi-runtime dumps as its reference. `text.py` holds the two forms the model writes and their labels,
  `audio.py` the log-mel and training's augmentation. `data.py` reads the training and evaluation data and `prepare/`
  makes it from the raw sources, one module per source or step. `train.py`, `evaluate.py`, `cli.py` (the one command
  `chibi-asr`: recognize, prepare, train, evaluate, checkpoint), and `modal/app.py` for runs on Modal.
- `tests/`: shared fixtures in `conftest.py`, one `test_<module>.py` per module tested. Data, runs, checkpoints and audio
  stay out of Git.
- `assets/`: the README's images and the icon for the repository's social image. The benchmark figures are drawn by
  a script shared with the other chibi repositories, outside them.
- `huggingface/README.md`: the card of the Hugging Face repository.

## Checkpoints

- A checkpoint is a folder: `model.safetensors`, float32 under the names `model.py` gives, and `config.json` with
  `format`, `model`, `name`, `version`, `license`, `source` (this repository and the commit), `data` (the credits of the
  training data) and every constant the computation uses. Nothing is filled in from a default.
- A change of a parameter's name or shape, or of a key's meaning, raises `format`.

## Code

- Comments are English, few, and say only what the code cannot: a quirk and the failure it causes, a measured value with
  its condition and date, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of its responsibilities; split it along a coherent part.
- No fallback: fail loudly rather than degrade silently.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a configured value.
- Training longer than about 15 minutes runs on Modal.

## Publishing

- The Hugging Face repository simulacra-inc/chibi-asr holds the released checkpoint at its top with
  `huggingface/README.md` as its card. chibi-runtime adds its GGUF files under `chibi-runtime/`; speech.cpp's files go to
  a repository of their own, simulacra-inc/chibi-asr-GGUF, since its catalog takes only GGUF files at a repository's top.
- A release is the version of `pyproject.toml`, tagged `v<version>` here and on Hugging Face when its files are uploaded:

  ```sh
  hf upload simulacra-inc/chibi-asr runs/base . --include model.safetensors --include config.json
  hf upload simulacra-inc/chibi-asr huggingface/README.md README.md
  hf repos tag create simulacra-inc/chibi-asr v0.1.0
  git tag v0.1.0 && git push origin v0.1.0
  ```

## Workflow

- `uv run pytest` before committing. Commit to main as the work goes, with one English sentence in the imperative and a
  body that says what and why.
- No docs/: this file and a short README.md are the documentation.
- The released weights were converted once from an earlier version of this code; no code here reads its forms.
