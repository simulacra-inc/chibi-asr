---
license: apache-2.0
language:
- ja
pipeline_tag: automatic-speech-recognition
library_name: chibi-asr
tags:
- speech-recognition
- conformer
- ctc
- streaming
- browser
datasets:
- reazon-research/reazonspeech
- mozilla-foundation/common_voice_17_0
- wikimedia/wikipedia
metrics:
- cer
---

# chibi-asr

A small Japanese speech recognizer, 27.7M parameters: 16 kHz audio to its reading in kana and its display text. It
writes the text while the speaker is talking, 0.64 s at a time, and reads the utterance again when they stop. The code,
the training and the full benchmarks are in [simulacra-inc/chibi-asr](https://github.com/simulacra-inc/chibi-asr).

## Files

| File | What it is |
|---|---|
| `model.safetensors`, `config.json` | The checkpoint, float32, for the `chibi_asr` Python package (110.9 MB) |
| `chibi-runtime/chibi-asr-int8.gguf` | For [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) in the browser, int8 weights (30.0 MB) |
| `chibi-runtime/chibi-asr-int4.gguf` | The same with int4 weights (18.0 MB) |

The GGUF files are chibi-runtime's own layout and run only with chibi-runtime.

## Use

In Python, with the package of the GitHub repository:

```sh
pip install git+https://github.com/simulacra-inc/chibi-asr
hf download simulacra-inc/chibi-asr model.safetensors config.json --local-dir chibi-asr
```

```python
import chibi_asr

rec = chibi_asr.load("chibi-asr")
r = rec.recognize(samples)          # 16 kHz float samples in -1..1
print(r.text, r.kana)               # the display text, and the reading in katakana
print(rec.stream(samples).ctc)      # the text shown while speaking
```

In the browser, with the npm package [chibi-runtime](https://www.npmjs.com/package/chibi-runtime), which fetches the
file from this repository and keeps it in the browser's cache:

```js
import { load } from "chibi-runtime/asr";

const recognizer = await load("chibi-asr");                    // int8; "chibi-asr:int4" for the smaller file
console.log(JSON.parse(recognizer.recognize(samples)).sel);   // samples: an Int16Array at 16 kHz
```

## Benchmarks

Character error rate of the display text on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1 (18,318 utterances), scored with [jacer](https://github.com/third-intelligence/jacer) 1.2 as
[Haas-ja-v1.0's card](https://huggingface.co/third-intelligence/Haas-ja-v1.0) scores it: CER strict in each set, and
the mean over the sets weighted by their hours, with CER flex and CER kana beside it:

| Model | Parameters | JSUT | JVNV | TEDxJP-10K | FLEURS | SpeechBSD | Mean | Mean, flex | Mean, kana |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chibi-asr | 27.7M | 10.0% | 9.5% | 16.8% | 9.3% | 8.8% | 12.1% | 9.6% | 6.7% |
| [moonshine-streaming-tiny-ja](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny-ja) | 27.0M | 9.1% | 11.5% | 12.7% | 10.5% | 8.5% | 10.8% | 8.6% | 5.8% |
| [whisper-ja-22M](https://huggingface.co/efwkjn/whisper-ja-22M) | 21.8M | 13.7% | 8.3% | 19.3% | 18.4% | 14.8% | 15.5% | 13.3% | 8.5% |

In Chrome on an Apple M5, on one thread, chibi-runtime runs the int8 file 29.7 times faster than real time with relaxed
SIMD and 20.6 times with SIMD, on 500 sentences of JSUT.

## Training data

- [ReazonSpeech v2](https://huggingface.co/datasets/reazon-research/reazonspeech), used under Article 30-4 of the
  Japanese Copyright Act and not redistributed, and the Japanese train and other sets of
  [Common Voice 17](https://commonvoice.mozilla.org/) (CC0).
- The Whisper large-v3 transcripts of ReazonSpeech
  ([japanese-asr/whisper_transcriptions.reazonspeech.all](https://huggingface.co/datasets/japanese-asr/whisper_transcriptions.reazonspeech.all))
  only select which captions to train on; they are not used as labels.
- Text injection with sentences of Japanese Wikipedia
  ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), 20231101.ja, CC BY-SA 4.0), and
  [Haqumei](https://github.com/o24s/haqumei) (Apache-2.0) for the readings of all the training data.

## License

The weights and the code are under the Apache License 2.0.
