# MiniCPM5-15B-A2.5B on the zenbook - working plan

Status: prep. Ported from the qwen4 engine (same box, same constraints).
Last updated: 2026-12-08.

## 1. The target

`openbmb/MiniCPM5-15B-A2.5B` (HF, apache-2.0), architecture
`MiniCPM5MoEForCausalLM`. From its `config.json`:

| field | value | note |
|---|---|---|
| hidden_size | 2048 | same as Qwen4 - all kernels apply |
| num_hidden_layers | 28 | 1 dense + 27 sparse |
| attention | 32 q heads, 2 kv heads, head_dim 128 | GQA, gated attention |
| MoE | 160 routed experts, top-16, 1 shared | moe_intermediate 512 |
| routed_scaling_factor | 3.66 | after norm_topk_prob |
| vocab | 130,560 | untied embedding and head |
| rope_theta | 5e6, max_pos 524,288 | no rope scaling |
| rms eps | 1e-6, silu | |

Approximate sizes: ~15B params BF16 = ~30 GB; at q4 ~7.5-9 GB, i.e. **the
whole model fits in 15.3 GB RAM at q4**. That is the structural difference
from Qwen4 (35B, 20 GB of experts, streamed from SSD): here decode can be
DRAM-served, and the SSD is only needed for the first touch.

## 2. Why this one is worth trying (and the honest limits)

- Fully resident at q4 -> the slow-state problem of Qwen4 (page-cache
  thrash) largely disappears.
- Simple, standard transformer: no Gated DeltaNet, no hyper-connections,
  no PLE/engram table, no block-sparse indexer. The port is a normal
  llama-style forward pass plus a top-16 router.
- KV is the context limit: 28 layers x 2 kv heads x 128 dim x 2 (k+v) x 4 B
  = **57.3 KB/token f32** (28.7 f16, 14.3 q8). At 128K: 7.3 GB f32,
  3.7 GB f16, 1.8 GB q8. With the model at q4, 128K is RAM-feasible only
  with f16/q8 KV.
- Attention compute is the real 128K wall, not RAM: ~30 GFLOP/token at
  128K (28 layers x 32 heads x 128 dim x 128K x 2 x 2), so ~0.3-0.6 s/token
  at 100 GFLOP/s. 32K is ~4x cheaper. "Usable 128K" is a speed question
  first, a memory question second - record both when we get there.

## 3. Porting map from qwen4

Copy mostly as-is (generic infrastructure):
- `src/sys.c`        thread pool, pread, mmap
- `src/hw.c`         CPU/cache detection
- `src/dispatch.c`   ISA tiering skeleton (kernel list changes)
- `src/kernels_x86_64.S`, `kernels_x86_fallback.S`, `kernels_aarch64.S`,
  `kernels_scalar.c`  (dot_f32/q8/q4, rmsnorm, vec ops) - generic
- `src/container.c` + `src/qw4.h`  container format (generic quantised container)
- `src/sample.c`, `src/serve.c`, `src/tokenizer.c` (tokenizer format TBD)
- `src/plan.c`       adapt to this model shape
- `tools/qw4out.c`   container writer
- `tools/safetensors2qw4.c`  converter - rewrite the tensor-name mapping
- `build.sh`, `Makefile`, `AGENTS.md`  rename/adapt

Drop entirely: GDN (`gdn_*`), hyper-connections (`hc_*`), PLE/engram,
QSA indexer + block-sparse attention.

Write new:
- `src/model.c` forward for MiniCPM5: embed -> per layer {rmsnorm, gated
  GQA (+rope), o_proj, residual, rmsnorm, MoE (shared + top-16 routed),
  residual} -> final norm -> head. Layer 0 has a dense FFN (8192).
- Router: softmax over 160, top-16, renormalise (norm_topk_prob), scale by
  3.66. Group/topk_group are 1/1 - no group logic.
- Gated attention: verify from the HF modeling code which tensor holds the
  gate and where it multiplies (it is a per-head gate on the attention output,
  typically sigmoid(gate) * attn_out before o_proj).
- Expert slab layout: 160 experts x (gate,up,down) at 512x2048.

## 4. Correctness reference (open item)

We need a trusted reference for the first tokens. Options:
- install torch + transformers (CPU) and run the BF16 model - ~2-3 GB
  install, slow but authoritative;
- cross-check against a published GGUF (bartowski) via llama.cpp;
- bit-compare logits on a short prompt.
Decide before writing the forward pass, not after.

## 5. Quant plan

Start q4 everywhere the qwen4 engine already has asm (`dot_q4`), q8 for the
attention projections/head/norms-adjacent, f32 norms. Then:
1. quality sweep per tensor class (ppcheck-style paired NLL),
2. expert alphabet 4 -> 3.5/3 with the codebook work if quality allows,
3. f16 block scales (container v2 - the format already exists in qwen4 and is
   one commit to port),
4. KV f16 then q8 (already built),
5. prefix snapshot reuse (already built) - matters more here, since 128K
   prefill is the expensive thing and chat re-sends it.

## 6. Immediate sequence

1. [doing] create tree, write this plan, fetch config/tokenizer/index (small).
2. download BF16 shards (~30 GB, throttled per R8, 2 connections) - only when
   the box is free of qwen4 benches.
3. copy the generic engine files, rename, build a "loads the safetensors
   header" skeleton.
4. write the forward pass + converter mapping.
5. reference logits, then ppcheck-style gate, then speed.
