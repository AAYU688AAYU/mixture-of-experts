"""Download and tokenize WikiText-103 into compact uint16 numpy memmap files."""

import argparse
import os
import time
import numpy as np
import tiktoken
from datasets import load_dataset


def tokenize_split(ds_split, enc, out_path, eot_token):
    t0 = time.time()
    tokens = []
    # Concatenate documents with <|endoftext|> separator (standard LM protocol)
    for text in ds_split["text"]:
        if text:
            tokens.extend(enc.encode_ordinary(text))
            if text.endswith("\n"):
                tokens.append(eot_token)
    arr = np.asarray(tokens, dtype=np.uint16)
    arr.tofile(out_path)
    dt = time.time() - t0
    print(f"Wrote {out_path}: {len(arr):,} tokens ({arr.nbytes / 1e6:.2f} MB) in {dt:.1f}s")
    return len(arr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=os.path.join(os.path.dirname(__file__), "data", "wikitext103"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot_token = enc.eot_token  # 50256

    print("Loading Salesforce/wikitext (wikitext-103-raw-v1)...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    split_map = {
        "train": "train.bin",
        "validation": "val.bin",
        "test": "test.bin",
    }
    for hf_split, filename in split_map.items():
        out_path = os.path.join(args.out_dir, filename)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            n_tok = os.path.getsize(out_path) // 2
            print(f"Skipping {out_path} (already exists, {n_tok:,} tokens)")
            continue
        tokenize_split(ds[hf_split], enc, out_path, eot_token)


if __name__ == "__main__":
    main()

