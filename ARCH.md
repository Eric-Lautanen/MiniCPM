# MiniCPM5-15B-A2.5B — architecture prep notes (2026-12-08)

Source: `openbmb/MiniCPM5-15B-A2.5B` config.json + safetensors index (in `bf16/`),
transformers `modeling_minicpm5_moe.py` + `configuration_minicpm5_moe.py`.
Status: PREP ONLY. No engine code yet. qw4 wrap-up sequence finishes first.

## Config (checkpoint config.json + class defaults)

| field | value |
|---|---|
| architecture | MiniCPM5MoEForCausalLM (`minicpm5_moe`) |
| layers | 28 (layer 0 dense MLP, layers 1-27 sparse MoE; `first_k_dense_replace=1`) |
| hidden / intermediate (dense) | 2048 / 8192 |
| attention | 32 Q heads, 2 KV heads (GQA x16), head_dim 128, no biases |
| rope | theta 5,000,000, plain (no scaling), max_position_embeddings 524288 |
| MoE | 160 routed experts, intermediate 512, top-16, 1 shared expert, routed_scaling_factor 3.66 |
| router | DeepSeek-style grouped top-k, but `n_group=1, topk_group=1` -> plain top-16 over all 160; `norm_topk_prob=True` |
| vocab | 130560, untied embeddings (`lm_head.weight` present in checkpoint) |
| params | 15.0B BF16 (30,005,121,920 bytes over 6 shards, 13,269 tensors) |
| eos / bos / pad | [1, 130073] / 0 (`<s>`) / 1 |

Checkpoint tensor layout differs from the transformers class layout:
experts are stored unfused per expert (`mlp.experts.{i}.{gate,up,down}_proj.weight`),
attention has only `{q,k,v,o}_proj` (no `q_gate_proj`), and there are **no bias
tensors anywhere** (verified against the index). The checkpoint `q_proj.weight`
is therefore the fused Q+gate matrix under the old name — shape CONFIRMED
[8192, 2048] BF16 via HTTP range-request header read of shard 5 (savant #2369)
with the Q/gate split PER HEAD (see Forward mechanics): head h owns rows
[h*256, h*256+256), Q = first 128, gate = last 128. NOT first/second half.

## Forward mechanics (from modeling code)

Per decoder layer (pre-norm, residual x2), no biases, no dropout at inference.
Source: transformers `src/transformers/models/minicpm5_moe/modeling_minicpm5_moe.py`
(model_type `minicpm5_moe`, needs transformers >= 5.6.2; the HF repo ships no
modeling file). Read from main branch 2026-12-08 — pin the version used for
Gate-0 reference outputs; main can move.

- Attention: `q_gate = q_gate_proj(x)` [2048 -> 8192], then
  `.view(..., -1, 2*head_dim)` and chunk on the last dim — so the split is
  PER HEAD, interleaved: head h owns output rows [h*256, h*256+256),
  Q_h = first 128, gate_h = last 128. Exact modeling lines:
  `query_gate_hidden_shape = (*input_shape, -1, 2 * self.head_dim)`,
  `query_states, gate_states = query_gate_states.chunk(chunks=2, dim=-1)`.
  (First/second-half over the whole 8192 is WRONG and passes any
  self-consistency check; Gate-0 logits are the catch. Savant #2365.)
  RoPE (rotate-half convention, theta 5e6, dim 128) applied
  to Q and K only, never to the gate. SDPA/eager: softmax(QK^T * 128^-0.5) V
  with GQA repeat x16. Output gated elementwise: `attn_out *= sigmoid(gate)`,
  then `o_proj`. (`use_gated_attention=False` checkpoints are rejected by the
  config validator.)
- Router (fp32): scores = sigmoid(Wx); choice scores = scores +
  `e_score_correction_bias`; top-16 indices by choice scores; weights =
  UNBIASED sigmoid scores gathered (the bias affects choice only), divided
  by (sum + 1e-20), x 3.66. The container keeps `mlp.gate.weight` and
  `mlp.gate.e_score_correction_bias` in f32 (0.33M + 160 elems per layer,
  ~35 MB total): bf16 rounding there moves routing at the third decimal and
  Gate-0 will show it. HF's own counts confirm the bias is real f32 storage:
  BF16 15,002,552,320 + F32 4,320 (= 27 layers x 160 experts).
- Experts: `down(silu(gate(x)) * up(x))` weighted per token, summed; plus the
  shared expert MLP (intermediate 512) added unweighted. Expert weights are
  3D [160, ...] in the class, per-expert 2D tensors in the checkpoint.
- Final RMSNorm (eps 1e-6), untied `lm_head`.
- Pitfalls (auditor #2367): there is **no q_norm/k_norm** in this
  architecture — do not port Qwen3-style per-head QK norm. The reference
  expert loop builds `one_hot(..., num_experts + 1)` with an index-160
  sentinel skip; our router emits only 0..159, but any mirrored loop must
  guard index 160 instead of indexing a 160-entry array with it. RMSNorm
  order: f32 variance -> x * rsqrt(var + eps) -> cast to input dtype ->
  x weight.

## Size arithmetic on the target box (8840HS, 15.3 GB RAM)

Expert params: 27 layers x 160 experts x 3 x (2048x512) = 13.590B exactly
(verified per-expert shapes [512, 2048] in shard 0's header; rest-of-model
1.413B from index total_size 30,005,121,920 B — the parameter sum closes
only under the fused q_gate reading of checkpoint `q_proj`, which is
independent evidence for it). Reconciliation residual: config-derived sum
closes to within 600,640 params (0.004%) of the exact 15.0026B; unnamed until
per-layer shapes are recomputed from shard headers (attn/norm tensors of
layers 1-13 still downloading at time of writing). Immaterial to the q4/q5
budget; close it from headers, not config, when shards land. Budget at 128K context with q8 KV (1.86 GiB)
and a 1 GiB arena, against 15.3 GiB RAM; qN costs N+0.5 bits/param
(f16 scale per 32), rest at q8 (auditor-verified arithmetic):

| experts | total GiB | slack GiB |
|---|---:|---:|
| q4 (7.12) | 11.38 | +3.9 |
| q5 (8.70) | 12.96 | +2.3 |
| q6 (10.28) | 14.54 | +0.8 |
| q8 (13.45) | 17.70 | -2.4 |

So **q5 is the top resident rung with headroom**; q8 experts only fit by
streaming. Ladder starts at q4-resident and works up to q5/q6 mixes.

KV per token (all layers): 28 x 2 KV-heads x 128 dim x 2 (K+V) = 14,336 elems
= 57,344 B f32 / 28,672 B f16 / 15,232 B as q8 blocks (34B/32). At 128K tokens
(decimal GB): 7.5 GB f32, 3.8 GB f16, 2.0 GB q8 (1.86 GiB). Decode at 128K reads
the full KV per token (~0.25 s/token at 8 GB/s) plus active experts q4 resident
~0.77 GB/token
(~0.10 s): floor ~0.35 s/token ~= ~3 tok/s at 128K — if those expert reads
came off the SSD they alone would be 0.47 s/token. Resident decode at depth
is arithmetically real; that is the bet.

The regime change vs qw4 (Qwen4-35B): Qwen's expert set is 20.1 GB at q4 and
can never be resident on 15.3 GB; MiniCPM5's is 7.12 GiB at q4 (4.5 bits/param:
4-bit weights + f16 scale per 32 — "q4" in this project always means 4.5 bpw,
never 4.0). Quants ladder starts at q4-resident and works up (per-token active
experts are 16/160, so expert *reads* per decode token at q4 =
27 layers x 16 x 1.77 MB = ~0.77 GB
if streamed, but resident from DRAM it is compute/dequant-bound instead).

## Open questions / risks

1. **Prefill at 128K is the wall.** No indexer/sparse attention in config:
   full causal attention at 128K tokens is 28 x 4n^2 x 4096 = 7.88 PFLOP —
   ~29 h at this box's measured q4 element rate, ~38 h cross-checked from
   qw4's measured 0.016 ms/ctx-token attention slope (0.016*T^2/2). Flash/
   chunked attention lowers memory, not FLOPs. So "usable 128K" can only
   mean *prefill once, snapshot, reuse* (qw4's serve already does exactly
   this: turn 2 at 12.1 s vs 100.5 s fresh) or accept day-scale first touch
   per document. Measure the rate at 4K/16K and extrapolate before
   promising any TTFT.
2. ~~`q_proj` fused-shape confirmation~~ DONE: [8192, 2048] BF16 confirmed
   by range-request header read (savant #2369). Remaining shape audit:
   per-layer recomputation from headers when shards 2-4 land (closes the
   600,640-param residual).
3. Tokenizer: checkpoint ships `tokenizer.json` (fast-tokenizer JSON, 9.9 MB),
   not vocab/merges text files. qw4's tokenizer loads separate vocab/merge
   blobs built by qw4tok from HF text files. Converter must extract
   vocab+merges from tokenizer.json (or the engine loads the JSON directly).
   Vocab 130,560 with `<think>`/tool special tokens in the chat template.
4. Chat template uses `<|im_start|>`/`<|im_end|>` markers that must tokenize
   as specials; serve path must match (qw4 serve uses its container tokenizer).

## Reuse map from qw4 (copy/adapt, do not reinvent)

- Kernels: dot_q4/q8 (+h variants), rmsnorm, vec_silu/sigmoid/add — all have
  scalar twins + selftest pattern. Router needs sigmoid (have it) + topk.
- Container format concepts (aligned tensors, dt tags) only if still wanted;
  a fresh minimal format may be simpler than porting v2/QWS2 snapshot code.
  Snapshot/prefix-reuse design transfers directly (serve is where 128K reuse
  pays).
- benchlock/sysguard measurement protocol (AGENTS.md R6) transfers wholesale.
- Converter: safetensors BF16 -> quantised, per-tensor dtypes, scale counters,
  paired ppcheck quality gates (ship band +/-0.03, claim band +/-0.01).
