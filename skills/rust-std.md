# Rust, std only - working skill

Hard rule: **never add a dependency.** If a crate would do it, write the std version.

## Errors
- Library: one enum per module, `#[derive(Debug)]`, manual `Display`, `impl std::error::Error`, `impl From<Inner>`.
- App boundary: `Box<dyn std::error::Error>` (or `+ Send + Sync`).
- `?` everywhere; `unwrap` only in tests or with `expect("invariant")`.
- Context beats strings: `Io { path: PathBuf, source: io::Error }`.
- One `From` impl, then `?` does the conversion.

## Collections
| need | use |
|---|---|
| ordered map/set | `BTreeMap` / `BTreeSet` |
| unordered, hot | `HashMap` (`with_capacity`) |
| queue / ring | `VecDeque` |
| priority | `BinaryHeap` (`Reverse` for min) |
| stack / small | `Vec` |
- `entry()`: `map.entry(k).and_modify(|v| *v += 1).or_insert(1)`.
- Pre-size: `Vec::with_capacity(n)`, `HashMap::with_capacity(n)`.
- `sort_unstable_by_key` unless stability matters.

## Iterators
- Prefer chains to index loops: `map/filter/filter_map/flat_map/fold/try_fold/scan/zip/chunks_exact/windows/peekable`.
- `collect::<Result<Vec<_>, _>>()` short-circuits.
- `try_fold` for fallible accumulation.
- `Cow<'_, T>` to avoid clones; take `&str`, return `String`; `impl Iterator` over boxed.
- A `.clone()` to satisfy the borrow checker is a smell: reorder scopes or split borrows first.

## Ownership
- Borrow fields separately; `&self.a` and `&mut self.b` coexist.
- Return borrows when you can: `fn name(&self) -> &str`.
- `Arc<T>` only for cross-thread sharing; `Rc` is not `Send`.
- Bind a temporary to a variable when a method chain fights its lifetime.

## Concurrency (std)
- Channels first: `mpsc` fan-in, worker pools fed by a channel.
- `Arc<Mutex<T>>` only for genuinely shared mutable state.
- `thread::scope` for borrowed threads; `thread::spawn` needs `move` + `'static`.
- Join handles: join them, or detach on purpose.

## I/O and process
- Always `BufReader` / `BufWriter`; flush explicitly.
- `PathBuf` + `Path`; `fs::read_to_string`; `fs::read_dir` with `?` per entry.
- `Command::new(..).args(..)`: use `.output()?`, then check `status.success()`.
- `for line in reader.lines() { let line = line?; }`; `io::stdin().lock()`.

## UI, std only
- Terminal: ANSI escapes (`\x1b[2J` clear, `\x1b[H` home, `\x1b[?25l/h` hide/restore cursor, `\x1b[?1049h/l` alternate screen). Restore terminal state on every exit path - a `Drop` guard, not a happy-path call.
- Windows console without crates: one small `unsafe` module with `extern "system"` for `GetStdHandle`, `GetConsoleMode`/`SetConsoleMode`, `WriteConsoleW`; every block carries `// SAFETY:` naming the invariant.
- Input: line-based `stdin().lock()` is portable; raw key events need console mode (Win) or termios via FFI.
- GUI means OS FFI (Win32 messages) - isolate the `unsafe` in a thin layer; everything above it is safe.
- Render into a `String`, write once per frame with a `BufWriter`, flush: fewer syscalls and no flicker.

## Quality bar
- `cargo fmt --check` clean; `cargo clippy --all-targets -- -D warnings` clean.
- **No `#[allow(...)]`** - fix the lint. A lint that is genuinely wrong gets one sentence in the reply, not a mute in the code.
- No `unsafe` except FFI, with `// SAFETY:` always.
- Public items get `///` docs; comments explain why.
- Tests: happy path + error path, and a loop over edge sizes (empty, one, many).

## Style
- `cargo fmt` layout; annotate types where inference is not obvious.
- Exhaustive `match` on domain enums - no `_ =>`.
- Tests: `#[cfg(test)] mod tests`, `assert_eq!` with a message.
- Doc comments only where they add information.

## Self-check
1. `cargo check`, then tests.
2. Fix the first error - later ones are usually cascades.
3. Fix the type; do not `as` it.
