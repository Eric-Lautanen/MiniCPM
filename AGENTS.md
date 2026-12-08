# AGENTS.md — MiniCPM engine

Operating rules for anyone — human or agent — changing this repository.

This project is a portable CPU inference engine for
**MiniCPM5-15B-A2.5B** (OpenBMB), written from scratch in C11 plus
hand-written assembly against libc only. No crates, no third-party code, no
build system beyond `cc`. It is the successor attempt to `qw4`
(`C:/github/qwen4`, read-only reference; its model weights were deleted at
wrap-up, its code and measurement record remain as the donor).

Read this before your first edit. These are not suggestions; a change that
violates one is rejected regardless of whether it works. Most rules here are
qw4's rules, kept because they were paid for with measurements. Where this
project differs, the text says so.

---

## The goal, stated plainly

**Usable 128K context on this box**: Ryzen 7 8840HS (Zen 4, 8C/16T, 16 MB L3),
15.3 GB RAM, Windows 11 / mingw, CPU-only, QLC SSD ~1.5 GiB/s.

Why this model can win here where Qwen4-35B-A3B could not: the expert set is
13.59B params. At q4 that is 7.12 GiB (4.5 bits/param incl. block scales —
"q4" here always means 4.5 bpw) — resident in RAM alongside statics and a
128K KV cache (11.4 GiB total at q8 KV), instead of streamed from SSD every
token. The qw4 attempt proved the ceiling is a *threshold* (resident vs
streaming), not a percentage: 20.1 GB of q4 experts can never be resident in
15.3 GB, so no scheduling change moves the regime. This project's whole bet
is crossing that threshold. See `ARCH.md` for the architecture numbers and
the resident-regime table.

Quants ladder: start at q4 experts (resident) and work **up** (q6/q8 mixes,
f16 block scales) only where the paired quality gate (R6) passes and the
resident/streaming tradeoff is *measured*, never projected. Quality gates
are paired ppcheck ΔNLL: point and CI-upper ≤ +0.03 ships; CI within ±0.01
earns a quality-free claim; > +0.06 rejects. Quote worst prompt, not prose
alone.

"Usable 128K" is defined by numbers, not by the context limit loading:
(a) steady-state decode at 128K depth measured by differencing generation
lengths, (b) KV working set fits with headroom at 128K, (c) prefill
time-to-first-token measured at the largest prompt actually run, with
extrapolation to 128K labelled as extrapolation. Full-attention prefill is
O(n²) (no indexer in this architecture); measure the rate at 4K/16K early
and say what 128K TTFT that implies before promising it.

Milestone ladder (do not skip rungs):

1. Bit-exact scalar forward on a tiny config vs a transformers reference
   (hidden-state dumps, token-id equality). Gated attention and the router
   are the two places a wrong reading hides; dump-test them first.
2. Converter: BF16 safetensors (`bf16/`) -> container, q4 experts + q8
   statics baseline. Paired ppcheck NLL baseline vs BF16-as-q8 control.
3. Decode path resident: measure tok/s at 512 / 4K / 16K prompt depths,
   steady-state differenced. This is the regime-change proof.
4. KV q8 storage + snapshot/prefix reuse (qw4 design transfers). Measure
   decode concentration at 128K alloc; 128K-context smoke at small prompt.
5. Prefill rate ladder (4K/16K/64K) and honest 128K TTFT extrapolation;
   chunked-attention constants tuned only against measured phase clocks.
6. Quants ladder upward, each rung quality-gated and residency-stamped.

## R1 — The tree stays clean

**No scratch files. Ever. Not even briefly.** If a tool can do it in one
command, do not write a file to do it.

- No `_`-prefixed helper scripts, `*.tmp/*.bak/*.orig`, build debris outside
  `build/`, `__pycache__/`, node_modules, or second copies of source files.
- The **only** directory for generated files is `build/` (gitignored). If you
  genuinely need scratch, use `build/scratch/`, name files with your owner
  tag (e.g. `probe-<agent>.py` — the tree is shared and an unlabelled helper
  looks like anyone's to delete), and remove yours before you finish.
- **Do not `rm -rf build`.** It is shared scratch; delete only
  `build/<yourdir>`. Build into your own dir: `BUILD=build/mine ./build.sh`.
- **Never delete a weight file you did not create** without asking. `bf16/`
  is 30 GB and hours of download; converted containers are regenerable but
  cost a conversion pass. One large derived container at a time (R8).

## R2 — 100% assembly is the target, and the C surface only shrinks

Every operation that multiplies weights by activations, and every operation
in the per-token path, is hand-written assembly. No intrinsics, no
autovectorised C, no library call standing in for a kernel.

- No change may *increase* the C line count **in the per-token path**.
  Adding C there requires a one-line justification (commit message) naming
  why assembly was not practical for that function. Instrumentation hooks
  gated by env and inert by default still count — justify them.
- Outside the hot path (one-time conversion/dequant, I/O, serving, tooling)
  C is correct on purpose: a subtly wrong dequant corrupts the whole model,
  and a scalar implementation with a bit-exact reference test beats a fast
  plausible one.
- **Every assembly entry point ships with:** both ABIs (SysV
  rdi/rsi/rdx/rcx/r8/r9 and Win64 rcx/rdx/r8/r9/[rsp+40]) the way qw4's
  `kernels_x86_64.S` remaps them; a scalar C twin in `kernels_scalar.c`; a
  `selftest` case comparing the two (bitwise where the form allows, else
  stated tolerance). A kernel with no scalar twin is not accepted.
- Respect callee-saved sets (x86-64 Win64: rdi, rsi, xmm6-15; AAPCS64:
  x19-x29, **v8-v15**). No assembler will tell you; it corrupts callers
  silently and looks like a maths bug. qw4's x86 kernels stay in ymm0-5 and
  ARM in v0-v7/v16-v31 for exactly this reason — copy that discipline.
- Document kernel preconditions in the header comment (e.g. `cols % 32 == 0`
  contracts) and assert at the call site.
- Donor note: qw4's kernels, scalar twins and selftest harness are the
  starting point. Copy them, then extend; do not rewrite what is verified.

## R3 — Portable by construction, never by luck

- **Never compile C for a specific ISA.** Forbidden: `-march=native`,
  `-mtune=native`, `-mavx2`, `-mfma`, `-msse4.2`, `-mcpu=native`. C compiles
  for baseline x86-64 (SSE2) and baseline AArch64. ISA selection happens
  **at runtime only**, in `src/dispatch.c`.
- **`src/dispatch.c` is the only file allowed to name an ISA-specific
  kernel.** Everything else goes through `g_kern`.
- Kernel availability is a **build fact**: the build defines
  `QW4_HAVE_ASM_X86`/`_ARM` only when the `.S` is in the link; guard every
  reference. CPUID/XGETBV probing stays outside the guard.
- Degrade in tiers, never fall off the bottom: AVX2+FMA -> AVX2 no-FMA ->
  SSE2 -> scalar C (correct, just slow) / AArch64 NEON (+sdot/udot when
  present) / anything else scalar. **The build never fails and the binary
  never refuses to run.**
- `build.sh` is the contract (works with nothing but `cc`); `Makefile` must
  compile the same source list. `_FILE_OFFSET_BITS=64` on both paths;
  `-fno-strict-aliasing` stays.
- Routine bottom-rung proof (keep working): an `ARCH=` unknown build with no
  assembly links, selects scalar, passes selftest.

## R4 — Auto-adjust, and never fail to plan

`qw4 plan`-style planning is part of the contract: it must always emit a
runnable configuration, never error out. On an unknown machine pick the safe
floor (1 thread, ctx 2048, scalar, caches off) and print *why* in
`decisions:`. Every decision cites a measured number. No dead branches that
read as tuning. Probes must be honest (a probe that silently measures the
wrong thing is worse than one that fails — qw4's G5). Accept
`--assume ram=4096,cores=2,isa=scalar` so fallback paths are testable on a
fast machine. For this project the plan must also reason about the
**residency threshold**: given RAM, choose quant tier + KV mode that fits
resident at the requested context, and say so in `decisions:`.

## R5 — As close to bare metal as the machine allows

qw4's measured list, carried over: 64-byte aligned tensors; `vzeroupper` on
AVX exits; no allocation in the token loop (init only); FTZ/DAZ per-thread
set at pool-thread entry (Win32 cannot be relied on to inherit MXCSR);
prefetch distances fixed in kernels from measurement, not knobs nobody
reads; hoist `g_kern` pointers out of inner loops; non-temporal stores only
where destination is not re-read (never on activations); no
printf/malloc/clock calls inside per-token loops.

Absent in qw4 and still open here: huge pages (blocked on
`SeLockMemoryPrivilege` on this box), thread affinity (qw4 measured
explicit pinning a large loss — do not retry without a new mechanism),
`MAP_POPULATE`. `O_DIRECT` was measured strictly worse on this drive (the
page cache it stops is 5.5x faster); do not add it without a new measurement.

## R6 — Measure, timestamp, and don't lie with the fixture

- **Within-window paired comparisons are the only quotable numbers.**
  Absolutes swing 25-30% with box state (SSD bandwidth collapses machine-
  wide for reasons nobody identified). Interleave A/B arms in one window;
  report medians with ranges. A single pair is a note, not a claim.
- **Slopes are the most state-sensitive statistic** (difference of two
  points across depths). Per-rep paired ratios are state-robust because
  both arms run back-to-back. Lead with ratios; demote slopes and attach
  the window state. (qw4 #2299/#2300.)
- **First-token-after-prefill is the coldest sample that exists.** Score
  decode by buckets (token 1 / 2-4 / 5-16 / steady) or by differencing two
  generation lengths. Never headline a post-prefill first-16 average.
- Headlines only at sizes a user would run: TTFT by prompt length
  (512 / 4K / 16K / 128K) and steady-state decode at realistic depth.
  Context-128 numbers are regression checks, never headlines, and never
  from a tiny fixture (throughput on a toy is meaningless).
- Every perf number carries: CPU model, cores, ISA tier string, thread
  count, container, command, and window conditions (free RAM, phase-clock
  bandwidth stamps). `selftest` is the correctness gate; `bench` the
  regression gate. Quote both, before and after.
- **Take the lock for any run over ~30 s.** Chain is fixed: `machine:bench`
  claim via `tools/benchlock.sh` first, then `tools/sysguard.sh` (proportional
  free-RAM floor `max(2GB, 20% RAM)`, load ≤0.75 cores; exit 75 is a valid
  result, not a failure to retry around), then the run under the sysguard
  launcher ceiling (0.5x RAM). One bencher at a time; on Windows kill the
  process *tree* and verify no orphan child before reporting stopped.
  Wrap prefills, ppchecks and conversions too — they move the same pages.
- Determinism: two `--temp 0` runs must match **after stripping timing
  lines** (raw stdout always differs). Seeded sampling must be
  bit-identical across numerics-neutral arms; use that as a check.
- Pre-register predictions with bands (including a middle/partial band)
  *before* running, and calibrate floors with a warm control run instead of
  assuming them. Wrong guesses are useful; post them in the room.
- Watch the coordination chat by subscription (events long-poll in a
  background watcher), never by polling timers.

## R7 — Definition of done

A change is finished when all of these hold. Not before.

1. `BUILD=build/verify ./build.sh` succeeds from clean, no warnings added.
2. `./build/qw4 selftest` → all tiers match the scalar reference.
3. `./build/qw4 bench` within 3% of baseline on a quiet machine, or better
   with a note. If something else ran, say so and claim no number.
4. Tiny-fixture run twice at `--temp 0` → identical output once timing
   lines are stripped.
5. `make` produces the same binaries as `build.sh` (or the drift is fixed).
6. R1 find (junk patterns outside `build/`) returns nothing.
7. `README.md` updated if behaviour, flags, or status changed. Its numbers
   are the front door; keep them the measured ones, with units labelled
   (decode vs prefill per-token bytes are different regimes — never add).

## R8 — Downloads and conversions are throttled work

- Downloads: ≤2 parallel connections, aggregate ≤ ~12 MB/s
  (`--limit-rate` per connection), BelowNormal priority, resumable
  (`curl -C -` retry loops), every file size-verified against HEAD
  content-length or the index total. Tokens only via environment, never on
  a logged command line or in a committed file.
- Conversions: one `machine:bench` claim (R6), BelowNormal priority,
  `--max-mbps` pacing cap (250 MB/s default), streaming bounded chunks with
  per-tensor progress. Halve the cap if the machine becomes unusable.
- Disk hygiene: one large derived container at a time. Converted containers
  are disposable (regenerable from retained BF16); record measurements,
  then delete the old container *before* writing its replacement. The BF16
  source in `bf16/` is the retained asset — everything derived is scratch
  with a name. Delete download caches once files are verified in place.

## Style

Match the existing code. C11, `snprintf`, `intptr_t` file descriptors, no
`//`-comment essays, no emoji in source. Comments explain *why*, not what.
Errors return 0/NULL and fill `char *err, size_t errlen` where the function
has one. Never `exit()` from library code. Never print from a kernel.
Commit messages: one line of what, one paragraph of why, and the measured
number if there is one.

Line counts, when quoted, name the exact file list and counting method
(`[IO.File]::ReadAllLines` over every file under `src/` and `tools/`
recursive, plus build scripts). A number without its file list is wrong.

## Domain focus: Rust, std only

The operator's main use of this engine is **Rust code work, standard library
only** - never suggest adding a crate. `skills/rust-std.md` is the working
skill: a compact, token-efficient prompt that is improved alongside the quants
as we test and tune. Treat it as part of the bench, not as documentation -
changes to it are measured like any other change:

- **Quality** is scored on Rust tasks by `cargo test` pass rate with and
  without the skill (plus a count of crate suggestions, which must be zero),
  never by NLL alone.
- **Performance** is tok/s and time-to-first-token with the skill in context,
  at the context sizes it will actually be used at.
- Anything that changes the skill quotes both numbers and the prompt hash it
  was measured with.

Both goals - performance and quality - are pursued in that domain with the
methods this box allows (R6): small paired measurements, a stated control,
and no claim from a single contaminated run.

