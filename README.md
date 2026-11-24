<p align="center"><img src="assets/banner.png" alt="chibi-asr" width="768"></p>

<p align="center">A small Japanese speech recognizer: 16 kHz audio to its reading in kana and its display text.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#training">Training</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 27.7M" src="assets/badges/parameters.svg">
  <img alt="Weights: 30.0 MB int8" src="assets/badges/weights.svg">
  <a href="https://github.com/simulacra-inc/chibi-runtime"><img alt="Runs in the browser with chibi-runtime" src="assets/badges/browser.svg"></a>
  <img alt="Python 3.11" src="assets/badges/python.svg">
</p>

chibi-asr is in development, and its weights are not published yet.

## Benchmarks

Accuracy is the character error rate of the display text on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v1.1 (18,318 utterances from five sets, punctuation removed and numbers written one way), next to small Japanese models on Hugging Face and two larger ones, each decoded as its card shows. Speed is chibi-runtime's in Chrome on an Apple M5, on one thread, on 500 sentences of JSUT.

<table><tr>
<td><img src="assets/benchmarks-accuracy.png" alt="Character error rates on asr-ja-bench v1.1, by model size" width="520"></td>
<td><img src="assets/benchmarks-speed.png" alt="Speed in the browser" width="380"></td>
</tr></table>

| Model | Parameters | JSUT | JVNV | TEDxJP-10K | FLEURS | SpeechBSD | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| [whisper-ja-22M](https://huggingface.co/efwkjn/whisper-ja-22M)¹ | 21.8M | 13.7% | 8.3% | 19.4% | 18.5% | 14.9% | 15.9% |
| [moonshine-streaming-tiny-ja](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny-ja) | 27.0M | 9.1% | 11.6% | 12.7% | 10.5% | 8.6% | 10.9% |
| [moonshine-tiny-ja](https://huggingface.co/moonshine-ai/moonshine-tiny-ja) | 27.1M | 10.5% | 14.9% | 22.0% | 12.8% | 11.1% | 15.9% |
| **chibi-asr** | 27.7M | **10.1%** | **9.5%** | **16.9%** | **9.4%** | **8.9%** | **12.7%** |
| chibi-asr, decoder only | 27.7M | 11.2% | 11.4% | 15.2% | 9.8% | 10.1% | 12.6% |
| [whisper-tiny](https://huggingface.co/openai/whisper-tiny), language ja² | 37.8M | 34.7% | 91.1% | 39.6% | 40.9% | 38.9% | 43.9% |
| [whisper-ja-51M](https://huggingface.co/efwkjn/whisper-ja-51M)¹ | 51.4M | 9.4% | 6.5% | 14.5% | 10.0% | 9.9% | 11.2% |
| [moonshine-base-ja](https://huggingface.co/moonshine-ai/moonshine-base-ja) | 61.5M | 9.6% | 17.8% | 20.2% | 10.5% | 14.8% | 15.4% |
| [whisper-base](https://huggingface.co/openai/whisper-base), language ja² | 72.6M | 24.0% | 68.1% | 25.4% | 25.0% | 19.4% | 29.1% |
| [japanese-wav2vec2-base-rs35kh](https://huggingface.co/reazon-research/japanese-wav2vec2-base-rs35kh) | 96.7M | 10.4% | 16.1% | 16.2% | 15.2% | 12.6% | 14.0% |
| [japanese-zipformer-base-k2-rs35kh](https://huggingface.co/reazon-research/japanese-zipformer-base-k2-rs35kh) | 98.2M | 9.6% | 9.6% | 12.6% | 10.6% | 9.1% | 10.9% |
| [japanese-hubert-base-k2-rs35kh](https://huggingface.co/reazon-research/japanese-hubert-base-k2-rs35kh) | 98.4M | 9.8% | 25.1% | 11.7% | 10.5% | 8.9% | 12.3% |
| [moonshine-streaming-small-ja](https://huggingface.co/moonshine-ai/moonshine-streaming-small-ja) | 112.9M | 7.9% | 8.9% | 10.3% | 7.4% | 10.1% | 9.2% |
| [kodama-ja-streaming-small](https://huggingface.co/ayousanz/kodama-ja-streaming-small)³ | 140.1M | 26.0% | 13.3% | 36.2% | 14.8% | 16.3% | 27.0% |
| [reazonspeech-k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2) | 159M | 6.4% | 8.2% | 8.8% | 7.4% | 5.5% | 7.6% |
| [whisper-small-ja](https://huggingface.co/vumichien/whisper-small-ja) | 241.7M | 17.1% | 24.4% | 24.1% | 16.4% | 14.7% | 20.5% |
| [whisper-large-v3](https://huggingface.co/openai/whisper-large-v3), language ja | 1.55B | 6.9% | 5.8% | 9.0% | 5.1% | 5.2% | 7.3% |

chibi-asr is the text `recognize` gives, the decoder's and the CTC's candidates rescored together; "decoder only" is the decoder's best beam alone.

1. The cards of whisper-ja-22M and whisper-ja-51M name their training sets only briefly, and list TEDxJP and Saruwatari Lab data among their test sets.
2. Whisper tiny and base often repeat one sound up to the token limit on JVNV's emotional speech.
3. kodama-ja-streaming-small often stops early or repeats itself on JSUT and TEDxJP-10K.

In the browser, with int8 weights (a 30.0 MB file) and 61.3 MB of WebAssembly memory, chibi-asr runs 29.7 times faster than real time with relaxed SIMD and 20.6 times with SIMD. The time includes the half second of silence `recognize` adds on each side of an utterance.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="The network of chibi-asr" width="900"></p>

The audio becomes an 80-bin log-mel spectrogram every 10 ms, two convolutions shorten it to a frame every 40 ms, and a Conformer encoder of 12 blocks reads it. A kana CTC head writes the reading, and a display CTC head writes the text while the speaker is talking, 0.64 s at a time. When they stop, the whole utterance is read again with 0.5 s of silence before and after it, and an attention decoder's beam search and the CTC's candidates are rescored together; the best is the display text.

## Requirements

- Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Recognition needs PyTorch, NumPy and safetensors, and a CPU is enough.
- Making the data also needs Haqumei 0.12.4 and the other packages of the `data` extra, and training and evaluation run on [Modal](https://modal.com) (the `modal` extra).

## Install

```sh
git clone https://github.com/simulacra-inc/chibi-asr.git
cd chibi-asr
uv sync
```

## Quick start

A checkpoint is a folder with `model.safetensors` and `config.json`.

```python
import chibi_asr

rec = chibi_asr.load("runs/base")
r = rec.recognize(samples)          # 16 kHz float samples in -1..1
print(r.text)                       # the display text, rescored when the speaker has stopped
print(r.kana)                       # the reading in katakana, with _ for pauses and ？ for a rising end
print(rec.stream(samples).ctc)      # the display text shown while speaking, 0.64 s at a time
```

`recognize` adds 0.5 s of silence before and after the audio: on audio cut tightly around speech, the CTC heads often write nothing without it. `stream` reads the audio as it comes.

## Command line

```sh
uv run chibi-asr recognize runs/base a.wav
```

The same command also has `prepare <step>`, `train`, `evaluate` and `checkpoint`; `uv run chibi-asr --help` lists them.

## Training

The data steps, training and evaluation run on Modal. Fetching ReazonSpeech and the Whisper transcripts needs a Hugging Face token in the Modal secret `huggingface`, and the text injection reads Wikipedia sentences with their readings from `/text/pseudo` on the volume. Training is one run of 40,000 steps on four H100s. The released weights were trained on the same data with the same settings in three stages; one run should match them, but this has not been checked.

```sh
uv sync --extra data --extra modal
uv run modal run --detach src/chibi_asr/modal/app.py::reazon         # ReazonSpeech v2 and its index
uv run modal run --detach src/chibi_asr/modal/app.py::whisper        # the Whisper large-v3 transcripts
uv run modal run --detach src/chibi_asr/modal/app.py::captions       # the captions that agree with them
uv run modal run --detach src/chibi_asr/modal/app.py::common_voice   # Common Voice 17 and FLEURS
uv run modal run src/chibi_asr/modal/app.py::vocab                   # the display characters
uv run chibi-asr prepare jsut jsut_ver1.1/basic5000 jsut500.npz && uv run modal volume put chibi-asr jsut500.npz /eval/jsut500.npz
uv run modal run --detach src/chibi_asr/modal/app.py::train --name final
uv run modal volume get chibi-asr /runs/final/40000 runs/final
```

For asr-ja-bench, put `jsut_ver1.1.zip`, `jvnv_ver1.zip` and `TEDxJP-10K_v1.1` (reconstructed with [its repository](https://github.com/laboroai/TEDxJP-10K)'s instructions) in `/eval/asr-ja-bench-v1.1/upstream/` on the volume; FLEURS and SpeechBSD come from the Hugging Face Hub, and SpeechBSD asks you to accept its terms first.

```sh
uv run modal run src/chibi_asr/modal/app.py::asr_ja_bench
uv run modal run src/chibi_asr/modal/app.py::evaluate --checkpoint /vol/runs/final/40000 --tag final --asr-ja-bench
```

To run a model you trained in the browser, convert it and load it with
[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime#your-own-model).

## Acknowledgements

- The training audio is [ReazonSpeech v2](https://huggingface.co/datasets/reazon-research/reazonspeech), used under Article 30-4 of the Japanese Copyright Act and not redistributed, and the Japanese train and other sets of [Common Voice 17](https://commonvoice.mozilla.org/) (CC0).
- The Whisper large-v3 transcripts of ReazonSpeech ([japanese-asr/whisper_transcriptions.reazonspeech.all](https://huggingface.co/datasets/japanese-asr/whisper_transcriptions.reazonspeech.all), no terms stated on its card) only select which captions to train on; they are not used as labels.
- The text injection uses sentences of Japanese Wikipedia ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), 20231101.ja, CC BY-SA 4.0), and [Haqumei](https://github.com/o24s/haqumei) (Apache-2.0) gives the readings of all the training data.
- The benchmarks use [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v1.1 with [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut), [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) (CC BY-SA 4.0), [TEDxJP-10K](https://github.com/laboroai/TEDxJP-10K) (Apache-2.0), [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) and [SpeechBSD](https://github.com/ku-nlp/speechBSD) (CC BY-NC-SA 4.0), and compare with the models in the table, each under its own license.

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)).
