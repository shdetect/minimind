"""Offline parallel tokenizer & sequence packer for MiniMind pretraining.

Packs JSONL documents (``{"text": ...}``) into a flat, zero-pad ``uint16``/``uint32``
binary stream (``[BOS] + doc_tokens + [EOS]``) plus a small ``.meta.json`` sidecar.
The same packed ``.bin`` serves any ``--max_seq_len`` at O(1) memmap cost.

Usage:
    python dataset/pack_pretrain.py \
        --input dataset/pretrain_t2t.jsonl \
        --output /tmp/minimind_packed/pretrain_t2t.bin \
        --tokenizer model --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from transformers import AutoTokenizer

_WORKER_TOK = None
_WORKER_BOS = 1
_WORKER_EOS = 2
_WORKER_DTYPE = np.uint16


def _init_worker(tokenizer_path: str, bos_id: int, eos_id: int, dtype_name: str) -> None:
    global _WORKER_TOK, _WORKER_BOS, _WORKER_EOS, _WORKER_DTYPE
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOK = AutoTokenizer.from_pretrained(tokenizer_path)
    _WORKER_BOS = bos_id
    _WORKER_EOS = eos_id
    _WORKER_DTYPE = np.dtype(dtype_name)


def _encode_chunk(lines: list[str]) -> tuple[bytes, int, int]:
    texts = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        text = str(obj.get("text", ""))
        if text:
            texts.append(text)
    if not texts:
        return b"", 0, 0
    enc = _WORKER_TOK(texts, add_special_tokens=False).input_ids
    bos, eos = _WORKER_BOS, _WORKER_EOS
    total = sum(len(ids) + 2 for ids in enc)
    arr = np.empty(total, dtype=_WORKER_DTYPE)
    pos = 0
    for ids in enc:
        n = len(ids)
        arr[pos] = bos
        if n:
            arr[pos + 1 : pos + 1 + n] = ids
        arr[pos + 1 + n] = eos
        pos += n + 2
    return arr.tobytes(), total, len(enc)


def _iter_line_chunks(path: str, chunk_lines: int):
    buf = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) >= chunk_lines:
                yield buf
                buf = []
    if buf:
        yield buf


def pack_jsonl(
    input_path: str,
    output_bin: str,
    tokenizer_path: str,
    workers: int = 16,
    chunk_lines: int = 4096,
) -> dict:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    vocab_size = len(tok)
    dtype_name = "uint16" if vocab_size <= 65535 else "uint32"
    bos_id = int(tok.bos_token_id)
    eos_id = int(tok.eos_token_id)

    out_dir = os.path.dirname(os.path.abspath(output_bin))
    os.makedirs(out_dir, exist_ok=True)
    tmp_bin = output_bin + ".tmp"
    meta_path = output_bin + ".meta.json"

    num_tokens = 0
    num_docs = 0
    chunks = _iter_line_chunks(input_path, chunk_lines)
    with open(tmp_bin, "wb") as fout:
        if workers <= 1:
            _init_worker(tokenizer_path, bos_id, eos_id, dtype_name)
            for raw, n_tok, n_doc in map(_encode_chunk, chunks):
                if raw:
                    fout.write(raw)
                    num_tokens += n_tok
                    num_docs += n_doc
        else:
            with Pool(workers, initializer=_init_worker, initargs=(tokenizer_path, bos_id, eos_id, dtype_name)) as pool:
                for raw, n_tok, n_doc in pool.imap(_encode_chunk, chunks, chunksize=1):
                    if raw:
                        fout.write(raw)
                        num_tokens += n_tok
                        num_docs += n_doc

    os.replace(tmp_bin, output_bin)
    elapsed = time.perf_counter() - t0
    meta = {
        "dtype": dtype_name,
        "num_tokens": num_tokens,
        "num_docs": num_docs,
        "vocab_size": vocab_size,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "source": os.path.abspath(input_path),
    }
    with open(meta_path, "w", encoding="utf-8") as fm:
        json.dump(meta, fm, indent=2)

    mb = os.path.getsize(output_bin) / 1e6
    print(
        f"Packed {num_docs:,} docs -> {num_tokens:,} tokens ({num_tokens/1e9:.3f}B) "
        f"[{dtype_name}, {mb:.1f} MB] in {elapsed:.1f}s ({num_tokens/elapsed/1e6:.2f}M tok/s)"
    )
    return meta


def main():
    p = argparse.ArgumentParser(description="Pack MiniMind pretrain JSONL into zero-pad memmap binary")
    p.add_argument("--input", required=True, help="Input JSONL path")
    p.add_argument("--output", required=True, help="Output .bin path (writes .bin + .bin.meta.json)")
    p.add_argument("--tokenizer", default="model", help="Tokenizer directory")
    p.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1), help="Parallel worker processes")
    p.add_argument("--chunk_lines", type=int, default=4096, help="JSONL lines per worker batch")
    args = p.parse_args()
    pack_jsonl(args.input, args.output, args.tokenizer, workers=args.workers, chunk_lines=args.chunk_lines)


if __name__ == "__main__":
    main()
