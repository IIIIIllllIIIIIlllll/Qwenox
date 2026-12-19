# Crash Diagnostics

When the engine or API crashes on someone else's machine, you usually cannot
reproduce it locally and have to work from whatever the user sends back.
Qwenox does three things for this: on crash the process writes a **crash
report** itself (with a small **minidump** on Windows); a **flight
recorder** logs continuously while running and is written out on crash; and
the API packs everything needed for troubleshooting into a **diagnostic
bundle** (zip) — the user only has to send that one file back.

## Prefill stalls

Search the engine log for `[prefill-watch]`. On Windows the API writes
`logs/engine-api-*.log`. Keep the log from the failed process. A restarted engine opens a new log.

After a serving prefill chunk is submitted, an independent thread monitors the wait for
the last layer event and final readback without calling HIP. It logs `stall` after
15 seconds without a newly completed layer or probe and every 30 seconds thereafter.
At 120 seconds by default it logs `timeout`, attempts a crash report and ends the engine
with exit code 86. All in-flight slots are interrupted. The timer excludes queuing,
PLE disk reads, kernel submission, inter-layer handoffs, subsequent MTP work and decode.
Event queries that return anything other than success or not-ready trigger an immediate
`query-error` with the HIP error code and exit code 1.

- `req/slot` identify the request and slot. `base/P` give the absolute chunk start and
  actual length. `done` is the highest confirmed layer and `next` the first unconfirmed
  layer. Both are zero-based with -1 for none. Ordinary token progress is an estimate
  based on completed layers.
- `kind` identifies GDN or QSA. The default `stage=layer` gives layer resolution.
  Set `QWENOX_PREFILL_TRACE=1` to add three events per layer for `hc-in`, `attention`,
  `hc-mlp` and `moe+write`. These probes can affect submission timing.
  `stage=readback` includes tail work and the copy after the last layer event.
  Event boundaries alone cannot identify a faulty kernel.
- `idle_ms` measures time without progress. `cancel` samples the cancellation flag.
  `hip_error/query_layer` identify a failed query. Free system memory and process
  resident memory are in MiB.
- Set `QWENOX_PREFILL_STALL_SEC` to 30–86400 seconds or 0 for warnings only.
  Invalid values select the default. On Windows set the environment before starting
  the API. Explicit HIP errors remain fatal.

For its own ready child exiting with code 86, the Windows API collects diagnostics
and retries once with the launch configuration. A stop request, an occupied port or
another exit of the replacement prevents further retries until a manual start.
External engines and Linux scripts use their own supervision. See the
[host regression](BUILD_EN.md#prefill-stall-regression).

## What the user does

**Windows (web launcher / tray app)**

- When the engine exits unexpectedly, the API automatically builds a
  diagnostic bundle. The web launcher's status details include its path, and
  it is always available under `logs\diag\`. The standalone
  `build\qwenox-win.exe` tray app also shows an "Engine crashed - diagnostics
  saved" notification; clicking it selects the zip in Explorer.
- If nothing crashed but something feels wrong (hang, slowdown, weird
  output), right-click the launcher or API tray icon → "Export diagnostics…".
  A few seconds later Explorer opens with the zip selected. If the engine is
  running, the bundle also includes a live snapshot of its current state.
- Bundles live in `logs\diag\`, keeping the 10 most recent. Crash reports
  live in `logs\crash\`.

**Linux (start_hgn.sh / start_gguf.sh, or the web launcher)**

- When the engine exits unexpectedly, the start script builds a diagnostic
  bundle automatically. A directly run script prints its path in the terminal;
  through the web launcher, that output is in the current `logs/launcher-*.log`.
- Manual: `build/qwenox-api --collect-diag`. It does not listen on any port,
  prints the zip path when done, and works while the engine is running.

**HTTP**: `POST /admin/diag` builds a bundle and returns
`{path, name, bytes, url}`; `GET /admin/diag/file?name=…` downloads it. When
`QWENOX_API_ADMIN_KEY` is set, both endpoints require that admin key; when no
key is set, no check is performed, same as the other `/admin` endpoints.

## What's in the bundle

| File | Content |
| --- | --- |
| `summary.txt` | why the bundle was built, the engine exit code and its meaning, the key points of each crash report, and a manifest of the bundle |
| `engine.log` / `api.log` | engine / API logs (engine: first 512 KB + last 8 MB; API: first 256 KB + last 4 MB) |
| `crash/*.txt` / `crash/*.dmp` | all crash reports and minidumps for this engine process, plus up to 6 other crash files within the time window (`.txt` and `.dmp` files are counted separately) |
| `crash/*.sym.txt` | Linux: report stack frames resolved to function names and source lines via `addr2line` |
| `engine-live.txt` | when the engine is still running at bundle time: flight recorder and last HIP call sites fetched via the `DIAG` verb |
| `engine-live.dmp` | Windows, engine started by this API and running: a live minidump (shows where each thread is stuck during a hang) |
| `system.txt` | OS version, CPU, memory, GPU and driver versions, TDR settings, power plan, GPU-related environment variables |
| `events.txt` | Windows event log: display driver resets (Display 4101), unexpected reboots / sleep-wake (Kernel-Power), bugchecks, low memory, WHEA hardware errors, app crash / hang (Application Error / WER / LiveKernelEvent) |
| `kernel.txt` | Linux: kernel log lines related to amdgpu/kfd/drm/OOM/segfault/hang |
| `service.conf` | configuration; values whose names contain KEY / TOKEN / SECRET / PASSWORD / AUTH are masked as `***` |
| `logs-index.txt` | file listing of `logs/`, `logs/crash/`, `logs/diag/` |

The event-log and kernel-log windows cover the engine's entire run, at
least 72 hours and at most 7 days.

**Privacy**: the bundle contains no request or reply bodies, no model
files, no KV cache. A minidump holds only thread stacks, the module list,
and a small amount of memory directly referenced from stacks, which can
include fragments of text being processed; if that matters, delete
`crash/*.dmp` and `engine-live.dmp` before sending — the `.txt` reports
already carry the essential information.

## How to read a crash report

File name: `crash-<program>-<pid>-<time>.txt`, where program is `engine` or
`api`. Top to bottom:

- `kind` / `code` / `signal`: crash category. On Windows this is an
  exception code (`0xC0000005` access violation, `EXCEPTION_STACK_OVERFLOW`
  stack overflow, …); on Linux a signal with `si_code` (`SEGV_MAPERR` =
  address not mapped, `SEGV_ACCERR` = mapped but wrong permissions).
  `abort` / `terminate` / `fatal` are deliberate process exits (uncaught C++
  exception, HIP call failure, KV page pool exhaustion, …), with `message`
  stating the reason.
- `last C++ exception thrown` (Windows): the most recently thrown C++
  exception; abort / terminate reports rely on it to show the cause.
- `thread`: the faulting thread, marked whether it is the main thread; on
  Windows also the module containing the thread's entry point (e.g.
  `amdhip64_7.dll+…` is a HIP runtime worker thread).
- `fault`: read / write / execute of an access violation, and the address
  accessed.
- `fault-region`: the memory state of that address at the time — the key to
  telling problem types apart:
  - `FREE` / `UNMAPPED`: the address was never mapped or the mapping was
    released. If a suitably sized mapping sits in an adjacent region, it is
    likely an out-of-bounds access or use-after-free; if the address looks
    nothing like a real pointer (very small, or garbage high bits), the
    pointer itself was probably corrupted.
  - `COMMIT … protect=READONLY` (or `r--p`): the mapping is still there but
    read-only; writing to it faults.
  - When a VRAM / shared-memory mapping goes stale (e.g. after a driver
    reset), the address typically lands in a range that simply does not
    exist, and `events.txt` shows a Display 4101 at the same time.
- `pc` / `pc-region`: module and offset of the faulting instruction.
- `registers`, `stack`: registers and the stack backtrace; Windows reports
  also include `code bytes` around the faulting instruction. Windows unwinds
  via `.pdata`; Linux uses `backtrace()`. When `pc` is not in an executable
  mapping (jumped to a bad address), Linux skips the backtrace and gives
  only a `stack scan`.
- `stack scan`: values on the stack that point into code regions — a source
  of clues when unwinding fails.
- `first-chance …` (Windows): recent fatal-class exceptions, including ones
  that were caught.
- `last HIP calls`: the engine's most recent HIP call sites (file:line and
  expression of the `CK(...)` macro), showing what copies or
  synchronizations were in flight before the crash.
- `flight recorder`: the last 512 events — request slotting, cache hits,
  prefill progress, decode progress, kvsnap / rckpt save/restore, graph
  capture, connections in/out.
- `environment`: at startup — OS, driver, power plan, TDR, HIP device and
  GPU stack DLL versions, `QWENOX_*` / `HIP_*` and related environment
  variables.
- `loaded modules` (Windows) / `/proc/self/maps` (Linux): module address
  tables, used to turn an address into "module+offset".

The engine log also carries two summary lines: `[crashdiag] CRASH …` and
`[crashdiag] report: <path>`.

## For developers: resolving a minidump to source lines (Windows)

`build_win.sh` generates PDBs for the engine and API by default
(`build/qwenox-engine-win.pdb`, `build/qwenox-win.pdb`). A PDB matches only
the exe from the **same build**. `release_win.sh` puts the PDBs into the
distribution's `build/` by default (`--no-symbols` excludes them), so the
package users receive already carries symbols and no separate symbol package
is needed; when cutting a release, just confirm that
`dist/<package>/build/qwenox-engine-win.pdb` and `qwenox-win.pdb` exist.

If you don't want users to have PDBs, pack with `--no-symbols` and keep your
own copy via `bash tools/pipeline/pack_symbols_win.sh`.

With a `.dmp` in hand, use the PDBs from the distribution's `build/` (or
your archived symbol package) and open it in WinDbg or cdb:

```
cdb -z crash-engine-1234-20261022-103433.dmp -y "<dist>\build;srv*%LOCALAPPDATA%\symbols*https://msdl.microsoft.com/download/symbols" -c ".ecxr; kv; ~*k; q"
```

`.ecxr` switches to the crash context, `kv` is the faulting thread's stack,
`~*k` dumps all threads. The crash report is also embedded in the dump's
comment stream (visible with WinDbg's `.dumpdebug`). AMD's DLLs ship no
public symbols, so frames inside `amdhip64_7.dll` show only "module+offset":
verify the DLL version with the PE timestamp in `BUILD-INFO.txt`, then
disassemble the function containing the offset (`dumpbin /disasm` or
`objdump -d --start-address=…`) and identify the runtime code from the
export table and embedded source-path strings.

On Linux, `build.sh` adds `-g1` to the engine's host code (line tables only;
GPU kernels and codegen are unchanged; `QWENOX_HOST_DEBUG=0` disables it),
and the bundle's `crash/*.sym.txt` is already resolved to functions and
source lines.

## Self-test

Before shipping, or on first run on a new machine, validate the whole chain
with one command:

- Windows (Git Bash, after `bash build_win.sh all`):
  `bash tools/crashdiag_test_win.sh`. About 1–2 minutes; no model contents are read.
  Part A manufactures crashes and checks reports and minidumps, but still requires a supported `gfx1151` GPU and HIP runtime.
  Part B builds and checks a diagnostic bundle. Part C has the API launch an engine that crashes at startup and checks automatic bundling;
  the API preflight requires the main model, n-gram, and any non-empty additional weight paths in `service.conf` to exist.
  Part C also requires both engine port 8730 and test API port 18731 to be free, and is skipped if either is occupied.
  Part D checks the PDBs. The final line is `CRASHDIAG WIN TEST: PASS / FAIL`.
- Linux: `bash tools/crashdiag_test.sh`. Parts A and B need no GPU
  (a standalone test program crashes in each way, then a bundle is built).
  Part C runs when `build/qwenox-engine` exists and requires a supported `gfx1151` GPU and runtime;
  part D tests a real bundle when `build/qwenox-api` exists.
  The final line is `CRASHDIAG LINUX TEST: PASS / FAIL`.

Trigger a single crash directly: `qwenox-engine --crash-test <kind>`, with
kind one of `write read exec abort throw stack thread fatal hipfatal`. You
can also use `QWENOX_CRASH_TEST=<kind>` together with
`QWENOX_CRASH_TEST_AT=start|ready|gen` to crash right after startup, when
the model is ready, or when the first request enters a slot. Direct engine
self-tests still perform `gfx1151` device selection and HIP initialization
first; without a supported GPU, the crash-handler self-test is not reached.

## Switches

| Setting | Effect |
| --- | --- |
| `QWENOX_CRASH_DIAG=0` | Do not install crash handling; no crash report or minidump is generated |
| `QWENOX_CRASH_DUMP=0` | Write only the text report, no `.dmp`; when the Windows API launches the engine, service.conf `CRASH_DUMP=0` is also honored, with the environment variable taking precedence |
| `QWENOX_CRASH_DIR` | Crash report directory (default `<working directory>/logs/crash`; launchers normally set the working directory to the project root) |
| `QWENOX_PDB=0` (build time) | `build_win.sh` does not generate PDBs |
| `QWENOX_HOST_DEBUG=0` (build time) | `build.sh` does not add line tables to the engine's host code |

## Implementation notes and trade-offs

- The code lives in `src/crashdiag.h` (shared by engine and API,
  header-only) and `src/api/diagpack.cpp`.
- **On Windows the report is written by the unhandled-exception filter**:
  only exceptions nobody catches get there, so probing access violations
  that the runtime catches with its own `__try` produce no false reports.
  The LLVM inside amd_comgr replaces the top-level filter with its own
  during HIP initialization and does not chain, so the engine reinstalls our
  filter at the top after HIP init, when the model is ready, when each
  request enters a slot, and every 1024 HIP calls; after writing our report
  it calls LLVM's filter, whose stack printout still lands in the log. Stack
  overflow and heap corruption can never be caught normally and are written
  on the spot by vectored exception handling.
- **Uncaught C++ exceptions**: MSVC's terminate handler is per-thread, so an
  exception that escapes a worker thread aborts directly and the report
  would not show the cause. Vectored handling therefore records the type
  name and `what()` at every C++ throw, and the report carries
  `last C++ exception thrown`.
- **Report writing is handed to a pre-created thread**: on stack overflow
  the faulting thread has no stack left, and the minidump should be written
  by another thread anyway. The report hits disk in three stages — core
  info first (taking no locks), then the module table, then the minidump —
  so even if one stage hangs, the earlier content is already saved.
- **The Linux signal handler uses only async-signal-safe calls**
  (`open`/`write`/`read`; number formatting is hand-rolled) and runs on the
  alternate signal stack. When done it returns so the faulting instruction
  re-executes and the process dies by the default action; the exit code and
  core dump are unaffected.
- **The minidump stays small**: thread info, module table, stacks, and
  memory directly referenced from stacks — not the 90+ GB of weights and KV
  in the process.
- **The flight recorder is a lock-free ring buffer**: 120 bytes per entry, a
  few hundred nanoseconds per record, tapped only at request-level and
  second-level points. HIP call sites record one compile-time string pointer
  and a timestamp each.
- **Background processes suppress the "has stopped working" dialog**:
  otherwise a crashed process would sit on the dialog without exiting and
  the supervisor would never get an exit code. Windows Error Reporting
  (WER) still logs its events as usual.
- **`__fastfail` (`0xC0000409`) bypasses every in-process handler**; in that
  case all you get is the exit code and the faulting module+offset from
  Application Error 1000 in `events.txt`.
