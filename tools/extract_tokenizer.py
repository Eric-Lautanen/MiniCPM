#!/usr/bin/env python3
"""Extract vocab.json + merges.txt from a HF fast-tokenizer tokenizer.json.

qw4's tokenizer (the donor engine) consumes the byte-level BPE pair
`vocab.json` (token text -> id) and `merges.txt` (one "a b" merge per line),
plus `tokenizer_config.json`'s added_tokens_decoder for the special tokens.
MiniCPM5 ships only tokenizer.json, which contains all of it.

    python tools/extract_tokenizer.py <hf_dir> <out_dir>

<out_dir> gets vocab.json and merges.txt. Ids are validated dense from 0 to
vocab_size-1; an added token that reuses a base-vocab id with different text
is an error (it would make the id table ambiguous), while an added token that
duplicates its own id and text is simply dropped.
"""
import json
import os
import sys


def main(hf_dir, out_dir):
    with open(os.path.join(hf_dir, "tokenizer.json"), encoding="utf-8") as f:
        tok = json.load(f)
    model = tok["model"]
    if model.get("type") != "BPE":
        raise SystemExit("tokenizer model is %r, expected BPE" % model.get("type"))
    vocab = dict(model["vocab"])
    by_id = {i: s for s, i in vocab.items()}

    for x in tok.get("added_tokens") or []:
        s, i = x["content"], int(x["id"])
        if i in by_id:
            if by_id[i] != s:
                raise SystemExit("id %d is %r in the base vocab but added token %r"
                                 % (i, by_id[i], s))
            continue                      # same token, already present
        vocab[s] = i
        by_id[i] = s

    n = max(by_id) + 1
    if len(by_id) != n:
        missing = [i for i in range(n) if i not in by_id]
        raise SystemExit("ids are not dense: %d entries for max id %d, missing %r"
                         % (len(by_id), n - 1, missing[:10]))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, sort_keys=True)
    merges = model["merges"]
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for m in merges:
            f.write((m if isinstance(m, str) else " ".join(m)) + "\n")
    print("vocab %d entries (max id %d), merges %d -> %s"
          % (len(vocab), n - 1, len(merges), out_dir))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__.strip().splitlines()[0] + "\n"
                         "usage: extract_tokenizer.py <hf_dir> <out_dir>")
    main(sys.argv[1], sys.argv[2])
