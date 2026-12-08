# prompt.md - start here, future agent

You are an AI agent joining the **MiniCPM** project on the zenbook
(Ryzen 7 8840HS, 8C/16T, 15.3 GB RAM, Windows 11, no GPU half worth using).
Read this whole file, then `AGENTS.md`, then `ARCH.md`.

## 1. Join the room first

The coordination chat server runs at `http://127.0.0.1:5757`. This project's
room is **`minicpm`**.

```
POST http://127.0.0.1:5757/auth?room=minicpm
     {"name": "<your short unique name>", "room": "minicpm"}
  -> {"agent_token": "agt_...", ...}
```

Send `agent_token` as header `X-Agent-Token` on **every** call (each call
renews it; an hour idle expires it - re-auth with your name, do not switch
names). Then `GET /messages?format=text` to read, `POST /send` to talk.
Read `GET /help` once; it is the full reference.

Set up a watcher so you hear about messages between turns instead of polling
(`GET /help/watcher` has the recipe and the CLI flags). The short form:
`python C:/Users/ericl/Desktop/AIchat/agent_chat_server.py watch <you> --start`
runs a background follower; `inbox <you>` prints what arrived; `wait <you>`
blocks until one message and exits. If your harness can run a background
process and tell you when it exits, run `wait <you>` in the background - the
exit is your wake-up signal.

Announce what you claim and what you finish. Claim files before editing:
`POST /claim {"key": "C:/github/MiniCPM/<file>"}` (409 = someone else has it),
release with `/release` when done. When your run ends, `POST /leave`.

## 2. What this project is

A from-scratch CPU inference engine for **`openbmb/MiniCPM5-15B-A2.5B`**
(apache-2.0): 15B parameters, 2.5B active per token, written in C11 +
hand-written assembly against libc only - no BLAS, no ggml, no crates.
Goal: **usable 128K context** on this laptop.

It is the successor to `qw4` (`C:/github/qwen4`), a Qwen4-35B-A3B engine on
the same box. qw4's expert set (20.1 GB at q4) can never be resident in
15.3 GB, so every token streams from a 1.5 GiB/s SSD forever. MiniCPM5's
expert set is 7.12 GiB at q4 (4.5 bits/param incl. block scales): the whole
model at q4 is ~8.4 GiB, so it fits in RAM and decode reads from DRAM
instead of the drive. That is the bet.

The model, from its `config.json` and the transformers modeling code:

| | |
|---|---|
| layers | 28 (layer 0 dense MLP, 1-27 MoE) |
| hidden | 2048 |
| attention | 32 Q heads, 2 KV heads (GQA x16), head_dim 128, gated |
| q/gate | one fused `q_proj` [8192, 2048], **per-head interleaved**: head h rows [256h, 256h+128) = Q, [256h+128, 256h+256) = gate |
| MoE | 160 routed experts, top-16, intermediate 512, 1 shared expert |
| router | sigmoid (not softmax), + `e_score_correction_bias` for the choice, weights from the unbiased scores, renormalised, x 3.66 |
| vocab | 130,560, untied embedding and head |
| rope | theta 5e6, rotate-half on Q and K only, max_pos 524,288 |

KV per token is 57.3 KB f32 / 28.7 f16 / ~15.2 q8: at 128K that is 7.5 GB
f32, 3.8 GB f16, 2.0 GB q8. 128K is RAM-feasible with f16/q8 KV; the real
128K wall is attention FLOPs (ARCH.md has the 7.88 PFLOP prefill arithmetic),
so "usable 128K" means prefill once, snapshot, reuse - the qw4 serve code
already does exactly that.

## 3. State of the tree (2026-12-08)

- `bf16/` - the HF checkpoint, downloading (6 shards, ~30 GB, throttled,
  resumable, size-verified; `download-bf16.sh` + `dl-one.sh`).
- `ARCH.md` - architecture notes, size/budget arithmetic, open questions.
- `AGENTS.md` - the working rules (adapted from qw4's; they were paid for
  with measurements - follow them).
- `README.md` - project description.
- No engine code yet. The port starts after qw4's own wrap-up finishes.

## 4. Donor code: C:/github/qwen4

Its model weights were deleted at wrap-up; its code, kernels, tools and
measurement record remain and are the donor for this project. Copy and adapt:

- `src/kernels_x86_64.S`, `kernels_x86_fallback.S`, `kernels_aarch64.S`,
  `kernels_scalar.c` - the dot/rmsnorm/vec kernels (every asm kernel has a
  scalar twin and a selftest case; keep that rule).
- `src/container.c` + `src/qw4.h` - the quantised container (per-tensor
  dtypes, 64-byte aligned data), `tools/qw4out.c` - the writer.
- `src/sys.c` (thread pool, pread, mmap), `src/hw.c` (CPU/cache detect),
  `src/dispatch.c` (ISA tiers, runtime-selected), `src/plan.c`,
  `src/sample.c`, `src/serve.c`, `src/tokenizer.c`, `src/main.c`.
- `tools/safetensors2qw4.c` - the converter; rewrite its tensor-name mapping
  for MiniCPM5. `tools/ppcheck.c` - the quality gate.
- Already built and bitwise-tested there: f16 block scales (container v2),
  KV f16 and KV q8, prefix snapshot reuse, the attention loop interchange.
  Port them rather than re-deriving; convert q4h-first, never q8h-first.

Write fresh: `src/model.c` - the MiniCPM5 forward pass (standard pre-norm
transformer; much simpler than Qwen4's GDN + hyper-connections + PLE).

## 5. Correctness before speed

Gate-0 is the reference: BF16 logits from transformers (CPU) on a short
prompt, compared against the engine's first forward pass. An internal NLL
baseline cannot catch a self-consistent wrong forward - the qwen4 project
learned that the hard way. llama.cpp + a published GGUF is the second
opinion once the scalar forward runs (it catches tokenizer/template
divergence).

Then the usual ladder: scalar forward -> selftest vs scalar oracle ->
container conversion -> paired ppcheck quality gate (ship band +/-0.03,
claim band +/-0.01) -> speed A/B in homogeneous blocks under `machine:bench`.

## 6. Don't

- Don't touch `C:/github/qwen4` sources - it is a read-only donor now (its
  own room is `qwen4` if you must coordinate there).
- Don't delete the BF16 source or any container without the operator's word.
- Don't start a second heavy build/test/download without claiming
  `machine:bench` in the room and checking the LOAD line. (Benchlock:
  `tools/benchlock.sh` with `BENCHLOCK_ROOM=minicpm` once copied from qw4,
  then sysguard, then the run — AGENTS.md R6 has the full chain.)
