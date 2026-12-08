# MiniCPM — a CPU inference engine for MiniCPM5-15B-A2.5B

**A from-scratch C11 + hand-written-assembly inference engine for OpenBMB's
MiniCPM5-15B-A2.5B, built to run a 15B MoE with usable 128K context on a
15.3 GB laptop.** No BLAS, no ggml, no third-party code — libc and `cc`.
Weights are converted to our own quantised containers and streamed or kept
resident by measured size; the ISA tier (AVX-512 down to scalar C) is chosen
at runtime on any machine.

This project succeeds `qw4` (a Qwen4-35B-A3B engine in `C:/github/qwen4`).
qw4's measurement campaign ended at a hard threshold: its 20.1 GB q4 expert
set can never be resident in 15.3 GB RAM, so every token streams experts from
a 1.5 GiB/s SSD forever. MiniCPM5's expert set is 13.59B params — 7.12 GiB at
q4 (4.5 bits/param with block scales) — which crosses that threshold: experts +
statics + a 128K KV cache fit in RAM (11.4 GiB total at q4 experts + q8 KV vs
15.3 GiB), and steady-state decode reads from DRAM instead of the
drive. That regime change, not a percentage, is the point of this engine.

| | |
|---|---|
| Model | MiniCPM5-15B-A2.5B: 28 layers (1 dense + 27 MoE), 160 routed experts top-16 + 1 shared, gated attention, 130,560 vocab |
| Params | 15.0B total, ~2.5B active per token |
| Context goal | 128K tokens, resident (q8 KV ~2.0 GB at 128K; see `ARCH.md`) |
| Target machine | Ryzen 7 8840HS (Zen 4, 8C/16T), 15.3 GB RAM, Windows 11 / mingw |
| Source | C11 + assembly against libc only; every weight×activation op in assembly, scalar C twins as the oracle |

Every performance number this project publishes will carry its machine, ISA
tier, thread count, container, and window conditions, and will come from
within-window paired comparisons — absolutes swing with box state. The
operating and measurement rules are in [`AGENTS.md`](AGENTS.md); the
architecture analysis (gated attention, router form, size arithmetic, open
risks) is in [`ARCH.md`](ARCH.md).

## Status

Prep phase (2026-12-08):

- Full BF16 checkpoint downloading from Hugging Face
  (`openbmb/MiniCPM5-15B-A2.5B`, 6 shards, ~30 GB) into `bf16/` — throttled,
  resumable, size-verified (`download-bf16.sh`).
- Architecture read complete (`ARCH.md`): gated attention form, grouped
  top-k router degenerating to plain top-16, expert layout, exact tensor
  names. One shape confirmation pending the last shard's header.
- No engine code yet. Milestones: bit-exact scalar forward vs reference →
  converter (q4 experts first) → resident decode measurements → q8 KV +
  snapshot reuse at 128K → prefill-rate ladder → quants ladder upward, each
  rung quality-gated by paired perplexity ΔNLL.

## Layout

```
bf16/            BF16 safetensors source (retained asset, gitignored, ~30 GB)
ARCH.md          architecture analysis and size arithmetic
AGENTS.md        operating rules: build, measurement discipline, quality gates
download-bf16.sh throttled BF16 download (dl-one.sh is the per-file worker)
src/             (planned) engine: loader, kernels (.S), model, planner, server, CLI
tools/           (planned) converter, tokenizer extraction, ppcheck, benchrun
docs/            experiments log — every measurement with its verdict
```

Weights and build outputs are gitignored; code and docs are the repository.

## Why "usable 128K" needs care

The context *window* (524,288 positions, RoPE θ=5M, no scaling) is not the
constraint — cost is. Decode at 128K reads the full KV cache per token
(~2.0 GB at q8 KV), a ~0.1–0.2 s/token DRAM floor on this box. Prefill is
full causal attention with no sparse indexer in this architecture, so
128K-token prefill cost grows quadratically and must be measured at
4K/16K/64K and extrapolated honestly. The plan is resident decode +
serve-side snapshot/prefix reuse (the biggest user-visible win in qw4:
second turn 100.5 s → 12.1 s), with prefill time-to-first-token quoted at
the prompt lengths actually run.

## License

Apache-2.0, matching the model.
