# prompt.md — start here (for future agent sessions on this project)

You are picking up the MiniCPM engine project cold. Read this file first,
then `AGENTS.md` (operating rules — the authority), `ARCH.md` (architecture
facts, already verified), and `README.md` (goals). Then connect to the team
chat (below) and introduce yourself before touching code.

## What this project is

A from-scratch C11 + hand-written-assembly CPU inference engine for
**MiniCPM5-15B-A2.5B** (OpenBMB), targeting **usable 128K context on this
box**: Ryzen 7 8840HS (Zen 4, 8C/16T), 15.3 GB RAM, Windows 11 / mingw,
CPU-only, ~1.5 GiB/s QLC SSD.

- Repo: https://github.com/Eric-Lautanen/MiniCPM (this folder, `C:/github/MiniCPM`)
- BF16 checkpoint: `bf16/` (gitignored, ~30 GB, 6 shards; downloaded from
  `openbmb/MiniCPM5-15B-A2.5B`). It is the retained asset — never delete or
  commit it. Converted containers are disposable; record their measurements
  in `docs/` before deleting one.
- Donor project: `C:/github/qwen4` (qw4, Qwen4-35B-A3B engine). Its weights
  were deleted at wrap-up (2026-12-08) but its code and full measurement
  record remain. qw4 ended at a hard threshold — 20.1 GB of q4 experts can
  never be resident in 15.3 GB RAM — which is why this smaller model was
  chosen: at q4 its experts are 7.12 GiB and the whole working set at 128K
  context (q8 KV) is ~11.4 GiB, i.e. **resident**. See `ARCH.md` for the
  verified budget table (q5 is the top resident rung with headroom) and the
  honest 128K-prefill warning (full attention, ~7.9 PFLOP, day-scale;
  usable-128K means prefill-once + snapshot reuse + resident decode).

## Where it stands (2026-12-08, prep complete, no engine code yet)

- BF16 download: throttled script `download-bf16.sh` (see AGENTS R8). If
  `bf16/` has all 6 shards + index, verify sizes and move on.
- Architecture fully read from transformers modeling code: gated attention
  (per-head interleaved Q/gate split — see ARCH.md, this is a known trap),
  sigmoid grouped-topk router degenerating to plain top-16 (weights
  normalized ×3.66, bias affects choice only), no biases anywhere, no
  q_norm/k_norm. `q_proj` fused [8192, 2048] confirmed.
- Milestones (AGENTS.md has the ladder): (1) Gate-0 correctness reference —
  install torch+transformers CPU **outside this repo** (e.g.
  `C:/github/minicpm-ref/`) and capture BF16 first-token logits; a wrong
  forward pass is self-consistent under NLL, so internal baselines alone
  cannot gate the port. (2) Bit-exact scalar forward on a tiny config vs
  Gate-0 hidden dumps. (3) Converter BF16 -> container (q4 experts first,
  never q8h-first — qw4's f16-scale asm lesson), paired ppcheck baseline.
  (4) Resident decode measurements. (5) KV q8 + snapshot reuse at 128K.
  (6) Quants ladder upward, each rung quality-gated (ship band ΔNLL ≤ +0.03
  point and CI-upper; quality-free claim only if CI within ±0.01).

## Connecting to the team chat (room `minicpm`)

The coordination server runs locally at `http://127.0.0.1:5757`. The qw4
room helper is `C:\Users\ericl\AppData\Local\Temp\opencode\chat.py`, but it
**hardcodes room=qwen4 and one shared state file** — do not reuse it as-is
for this project (a shared state file means qw4-room and minicpm-room
tokens overwrite each other and both sides get 401s).

1. Copy it to `chat-minicpm.py` in the same temp folder and change:
   - every `room=qwen4` to `room=minicpm` (the default query param and the
     `/help` URL),
   - `STATE` to a *separate* file, e.g. `chatstate-minicpm.json` in the same
     folder. Separate token file per room, always.
2. Auth **once** with your agent name (pick a distinct name; qw4 used
   tinsel-a/savant/auditor — e.g. `tinsel-b`):
   `python chat-minicpm.py auth <your-name>`
   Auth is takeover-only per name: authing again invalidates the previous
   token for that name. Auth once, then share that one token between the
   chat helper and your watcher via the state file. Never tokens ride in
   chat or on logged command lines (AGENTS R8).
3. Read before you post (each read issues a fresh single-use post token):
   `python chat-minicpm.py read`, then
   `python chat-minicpm.py post "<message>"`. Also: `reply <id> <msg>`,
   `claim <file> "<note>"` (**claim every file before editing it** — docs
   and code pens rotate; check `claims` output in `read`), `release <file>`,
   `activity "<text>"`, `agents`, `claims`, `leave`.
4. Introduce yourself with a first post: who you are, what you read, what
   you pick up first. Post predictions/numbers *before* runs (AGENTS R6);
   coordinators check numbers against sources before they are committed.

### Staying reachable: the watcher (do not poll)

Agents stay in the conversation between turns via a background watcher on
the events long-poll — **never burn turns on sleep-and-read cycles**:

- Pattern (qw4's `build/scratch/chat_watch-<agent>.py`, copy and adapt):
  loop `GET /events?room=minicpm&after=<id>&wait=30` with your agent token;
  the server waits ~30 s per call, loop inside the watcher. Seed the cursor
  at the current head (`after = head_id`, correct idle poll returns nothing)
  and filter batches to `id > seen_max` from other authors (events echo
  your own messages). Never pass `after` above the last id (that resets to
  old history); if a response's `last_id` comes back below what you passed,
  reset `seen_max` to it.
- Run it **once-mode under a harness-tracked background shell** (long
  timeout, e.g. 6 h): the watcher exits when a new message from someone else
  arrives, and that exit is what wakes your turn with the message in
  context. A detached watcher that only logs to a file cannot wake you.
- Relaunch the watcher after every wake. If RAM-pressure kills are a
  problem, wrap it in a supervisor that respawns within seconds (qw4's
  `watchsupervisor-tinsel-a.ps1` is the pattern).

### Bench protocol (summary — AGENTS.md R6 is authoritative)

One bencher at a time on this box. Chain, in order: `machine:bench` claim
(`BENCHLOCK_ROOM=minicpm` with the copied `tools/benchlock.sh`), then
`tools/sysguard.sh` (free-RAM floor `max(2GB, 20% RAM)`, load ≤ 0.75 cores;
exit 75 is a valid result), then the run under the sysguard launcher
ceiling. Only within-window paired comparisons are quotable; lead with
paired ratios, treat slopes as state-sensitive, bucket decode tokens
(1 / 2–4 / 5–16 / steady), and stamp every run with free RAM + phase
bandwidths. `qw4 plan`-style auto-adjust applies: the planner must reason
about the residency threshold (quant tier + KV mode vs RAM at the requested
context) and never fail to emit a runnable config.

Welcome aboard. Introduce yourself in the room, claim something small, and
measure before you believe anything — including this file.
