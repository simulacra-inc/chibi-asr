"""The Whisper large-v3 transcripts of ReazonSpeech (japanese-asr/whisper_transcriptions.reazonspeech.all, used to
distil kotoba-whisper) -> <raw>/<split>/<file>.jsonl.gz, lines {name, caption, whisper}. The dataset holds the audio
too, 2.5 TB of parquet, so only the text columns are read, by HTTP ranges taken from each file's footer. Needs
HF_TOKEN."""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

REPO = "japanese-asr/whisper_transcriptions.reazonspeech.all"
COLUMNS = ["name", "transcription", "whisper_transcript"]


class Sparse:
    """A read-only file over a URL that holds only the ranges fetched; pyarrow reads it."""

    def __init__(self, url, size, session):
        self.url, self.size, self.session = url, size, session
        self.pos, self.ranges, self.closed = 0, [], False

    def fetch(self, start, end):
        for attempt in range(6):
            r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=60)
            if r.status_code == 206:
                self.ranges.append((start, r.content))
                return
            time.sleep(2 ** attempt)
        raise RuntimeError(f"range {start}-{end} failed with {r.status_code}")

    def prefetch(self, spans, threads=16):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(lambda s: self.fetch(*s), spans))

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        for start, data in self.ranges:
            if start <= self.pos and end <= start + len(data):
                out = data[self.pos - start:end - start]
                self.pos = end
                return out
        self.fetch(self.pos, end)
        return self.read(end - self.pos)

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def close(self):
        self.closed = True


def column_spans(metadata):
    """Byte ranges of the text columns in each row group, neighbours merged."""
    spans = []
    for g in range(metadata.num_row_groups):
        rg = metadata.row_group(g)
        parts = []
        for c in range(rg.num_columns):
            col = rg.column(c)
            if col.path_in_schema.split(".")[0] not in COLUMNS:
                continue
            start = col.dictionary_page_offset if col.has_dictionary_page and col.dictionary_page_offset \
                else col.data_page_offset
            parts.append([start, start + col.total_compressed_size])
        for p in sorted(parts):
            if spans and p[0] <= spans[-1][1] + 4096:
                spans[-1][1] = max(spans[-1][1], p[1])
            else:
                spans.append(p)
    return [tuple(s) for s in spans]


def files():
    from huggingface_hub import HfApi
    return sorted(p for p in HfApi().list_repo_files(REPO, repo_type="dataset") if p.endswith(".parquet"))


def output(raw, path):
    return raw / Path(path).parent.name / (Path(path).stem + ".jsonl.gz")


def fetch_file(path, out, token):
    """One parquet file -> out; Whisper's tokens decoded with its tokenizer. Returns the rows."""
    import pyarrow.parquet as pq
    import requests
    from transformers import WhisperTokenizerFast
    tokenizer = WhisperTokenizerFast.from_pretrained("openai/whisper-large-v3")
    session = requests.Session()
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}"
    for attempt in range(8):        # the name resolves to a CDN location; retry while the Hub is busy
        r = session.head(url, headers={"Authorization": f"Bearer {token}"}, allow_redirects=False, timeout=60)
        if r.status_code in (301, 302, 307, 308):
            break
        time.sleep(5 * 2 ** attempt)
    else:
        raise RuntimeError(f"resolve failed: {r.status_code}")
    f = Sparse(r.headers["Location"], int(r.headers.get("X-Linked-Size") or r.headers["Content-Length"]), session)
    f.prefetch([(max(0, f.size - (1 << 18)), f.size)])         # the footer
    pf = pq.ParquetFile(f)
    f.prefetch(column_spans(pf.metadata))
    table = pf.read(columns=COLUMNS)
    names = table.column("name").to_pylist()
    captions = table.column("transcription").to_pylist()
    texts = tokenizer.batch_decode(table.column("whisper_transcript").to_pylist(), skip_special_tokens=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    with gzip.open(part, "wt", encoding="utf-8") as g:
        for n, c, w in zip(names, captions, texts):
            g.write(json.dumps({"name": n, "caption": c, "whisper": w.strip()}, ensure_ascii=False) + "\n")
    part.rename(out)
    return len(names)


def main(argv):
    ap = argparse.ArgumentParser(prog="chibi-asr prepare whisper", description=__doc__)
    ap.add_argument("raw", type=Path)
    args = ap.parse_args(argv)
    for path in files():
        out = output(args.raw, path)
        if not out.exists():
            print(f"{path}: {fetch_file(path, out, os.environ['HF_TOKEN'])} rows", flush=True)
