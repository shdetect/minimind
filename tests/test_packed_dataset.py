"""Verification tests for offline sequence packing and PackedPretrainDataset."""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.lm_dataset import PackedPretrainDataset
from dataset.pack_pretrain import pack_jsonl

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOK_DIR = os.path.join(REPO_ROOT, "model")


def test_pack_fidelity_and_dataset():
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    docs = [
        "MiniMind is a compact MoE language model.",
        "今天天气很好，我们在测试序列打包与零填充训练。",
        "",
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    ] * 40

    with tempfile.TemporaryDirectory() as td:
        jsonl_path = os.path.join(td, "sample.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
            f.write("\n")  # blank line edge case

        bin_single = os.path.join(td, "single.bin")
        bin_multi = os.path.join(td, "multi.bin")
        meta1 = pack_jsonl(jsonl_path, bin_single, TOK_DIR, workers=1, chunk_lines=16)
        meta4 = pack_jsonl(jsonl_path, bin_multi, TOK_DIR, workers=4, chunk_lines=16)

        assert meta1["num_tokens"] == meta4["num_tokens"]
        assert meta1["num_docs"] == meta4["num_docs"] == 120  # 40 empty strings skipped
        assert meta1["dtype"] == "uint16"
        assert open(bin_single, "rb").read() == open(bin_multi, "rb").read()

        # Verify exact token stream matches direct tokenizer encoding
        expected = []
        for d in docs:
            if d:
                expected.extend([tok.bos_token_id] + tok(d, add_special_tokens=False).input_ids + [tok.eos_token_id])
        actual = np.fromfile(bin_multi, dtype=np.uint16).tolist()
        assert actual == expected
        assert tok.pad_token_id not in actual, "Packed stream must contain zero <pad> tokens"

        # Same .bin serves multiple seq lengths cleanly
        for seq_len in (64, 128, 256):
            ds = PackedPretrainDataset(bin_multi, max_length=seq_len)
            assert len(ds) == len(expected) // seq_len
            x0, y0 = ds[0]
            assert x0.shape == (seq_len,) and y0.shape == (seq_len,)
            assert x0.dtype == torch.long and y0.dtype == torch.long
            # Every BOS position is masked to -100; every non-BOS position equals input_ids
            bos_mask = x0 == tok.bos_token_id
            assert bos_mask.any()
            assert (y0[bos_mask] == -100).all()
            assert (y0[~bos_mask] == x0[~bos_mask]).all()
            assert (x0 != tok.pad_token_id).all()

        # Negative indexing and bounds checking
        ds64 = PackedPretrainDataset(bin_multi, max_length=64)
        assert torch.equal(ds64[-1][0], ds64[len(ds64) - 1][0])
        try:
            _ = ds64[len(ds64)]
            raise AssertionError("Expected IndexError")
        except IndexError:
            pass

        # Multi-worker DataLoader safety (independent per-worker memmap)
        loader = DataLoader(ds64, batch_size=8, num_workers=4, shuffle=False)
        batches = list(loader)
        assert sum(b[0].shape[0] for b in batches) == len(ds64)
        assert torch.equal(batches[0][0][0], ds64[0][0])

    print("[PASS] pack fidelity, multi-worker bit-exactness, BOS masking, multi-seq_len & DataLoader safety")


if __name__ == "__main__":
    test_pack_fidelity_and_dataset()
    print("\nALL PACKED DATASET TESTS PASSED!")
