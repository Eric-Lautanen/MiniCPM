#!/bin/sh
# MiniCPM5-15B-A2.5B full BF16 download from HF (openbmb/MiniCPM5-15B-A2.5B).
# Throttled: at most 2 parallel connections (xargs -P 2), 5m per-connection
# rate cap (~10.5 MB/s aggregate), resumable, size-verified per file.
# Caller runs this under nice -n 10.
set -u
cd "$(dirname "$0")" || exit 1
mkdir -p bf16
rc=0
for f in config.json generation_config.json model.safetensors.index.json special_tokens_map.json tokenizer.json tokenizer_config.json chat_template.jinja README.md; do
    sh ./dl-one.sh "$f" || rc=1
done
printf '%s\n' model-00000-of-00006.safetensors model-00001-of-00006.safetensors model-00002-of-00006.safetensors model-00003-of-00006.safetensors model-00004-of-00006.safetensors model-00005-of-00006.safetensors \
  | xargs -P 2 -I{} sh ./dl-one.sh {} || rc=1
echo "DOWNLOAD_BF16_DONE rc=$rc"
ls -la bf16
