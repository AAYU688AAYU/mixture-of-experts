"""Download and tokenize a second LM corpus (FineWeb-Edu sample or Penn Treebank) for TNNLS generalization tests."""

import argparse
import os
import time
import numpy as np
import tiktoken
from datasets import load_dataset


def tokenize_stream(stream, enc, max_tokens: int, out_path: str, eot_token: int):
    t0 = time.time()
    tokens = []
    for row in stream:
        text = row.get("text") or row.get("sentence") or ""
        if not text:
            continue
        tokens.extend(enc.encode_ordinary(text))
        tokens.append(eot_token)
        if max_tokens and len(tokens) >= max_tokens:
            tokens = tokens[:max_tokens]
            break
    arr = np.asarray(tokens, dtype=np.uint16)
    arr.tofile(out_path)
    print(f"Wrote {out_path}: {len(arr):,} tokens ({arr.nbytes/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    return len(arr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="fineweb-edu", choices=["fineweb-edu", "openwebtext"])
    parser.add_argument("--train-tokens", type=int, default=50_000_000)
    parser.add_argument("--val-tokens", type=int, default=500_000)
    parser.add_argument("--test-tokens", type=int, default=500_000)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(here, "data", args.dataset.replace("-", "_"))
    os.makedirs(out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    if args.dataset == "fineweb-edu":
        print("Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...")
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    else:
        print("Streaming Skylion007/openwebtext...")
        ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)

    it = iter(ds)
    def take_next():
        for row in it:
            yield row

    # Reserve test, val, then train from the stream so splits are strictly disjoint
    for split, cap in [("test", args.test_tokens), ("val", args.val_tokens), ("train", args.train_tokens)]:
        out_path = os.path.join(out_dir, f"{split}.bin")
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"Skipping {out_path} (already exists)")
            continue
        tokenize_stream(take_next(), enc, cap, out_path, eot)


if __name__ == "__main__":
    main()

