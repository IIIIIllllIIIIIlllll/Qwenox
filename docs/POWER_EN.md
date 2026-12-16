# Power and Temperature Readings: What Is Trustworthy and Why

The console's "Power" and "Temperature" cards are backed by `src/api/power.cpp`. The target platform is exclusively `gfx1151` (Strix Halo). This document summarizes measured sensor behavior, why only whole-package power is displayed, why standalone user-space CPU power is unavailable, and how the engine controls host CPU synchronization power on Linux.

## TL;DR (`gfx1151`, Ryzen AI MAX+ 395 / Radeon 8060S)

| Reading | Status |
|---|---|
| Package power (`ASIC_P` / `power1_average`) | ✅ Trustworthy; the only accurate user-space power sensor |
| GPU power (`GFX_P`) | ❌ Stub (reports 11 W even at 99% GPU load); hidden |
| CPU power (`CPU_P`) | ❌ Stub (reports 3 W under full CPU load); hidden |
| SoC power | ❌ No sensor |
| GPU / SoC temperature | ✅ (Windows: ADL `T_GFX`/`T_SOC`; Linux: `amdgpu` `edge`/`junction`) |
| CPU temperature | Windows: ❌ always 0, hidden; Linux: ✅ `k10temp` (fallback `zenpower`) `Tctl`/`Tdie` |

**Standalone CPU power is unavailable to pure user-space software** (details below). The console only exposes verified sensors and hides stub channels rather than displaying fake zeros.

Hardware acceptance during development and verification is based on chip temperature: at or below `100 °C` is normal, and above `100 °C` indicates a real problem. Package power is recorded for diagnostics only.

## Read Paths

- **Windows**: ADL PMLog (`atiadlxx.dll` loaded at runtime via `ADL2_New_QueryPMLogData_Get`). This is the only official AMD user-space power channel on APUs; OverdriveN/5 does not report power on integrated GPUs.
- **Linux**: `amdgpu` hwmon sysfs `power1_average` (µW) + `tempN_input` (matched by `edge`/`junction` labels), with CPU temperature read from `k10temp` (falling back to `zenpower`) `Tctl`/`Tdie`.

Readings are instantaneous driver/sysfs snapshots with zero inference overhead. Unavailable fields are returned as `null` by the API and hidden automatically by the frontend.

## Measured Sensor Evidence (Windows, ADL PMLog)

Test method: `tools/npuprobe/pmlog.cpp` (`pmlog dump` prints every supported sensor) across three states — idle, 16-thread CPU full load, and GPU full load (`hipMemset` loop, `ACT_GFX` 99–100%).

### `gfx1151` (Ryzen AI MAX+ 395)

| Workload | `ASIC_P(23)` | `GFX_P(30)` | `CPU_P(33)` |
|---|---|---|---|
| Idle | 17 W | 1 W | 0 W |
| CPU full load | 72 W | 1 W | 3 W |
| GPU full load | 79 W | 11 W | 0 W |

- Only `ASIC_P` tracks real workload changes (~17 W idle, ~75 W loaded).
- `GFX_P(30)` is a stub (11 W at full GPU load), and no voltage/current channels (21/31) exist on this platform for cross-checking.
- `CPU_P(33)` is a stub (3 W at full CPU load).
- Channels 71/72 report supported but map to `PMLOG_RESERVED_13/14` in the ADL headers.
- `T_CPU(32)` is always 0 on Windows ADL; `T_GFX(28)` and `T_SOC(29)` report valid temperatures.

### Reference Comparison: 8745HS (Radeon 780M, non-target platform)

| Workload | `ASIC_P(23)` | `GFX_P(30)` | `GFX_V(21) × GFX_I(31)` | `CPU_P(33)` |
|---|---|---|---|---|
| Idle | 10–22 W | 18–25 W | 1.26 V × 20 A = 25.2 W | 2 W |
| CPU full load (GPU idle) | 44 W | 36–48 W | 1.26 V × 33 A = 41.5 W | 4 W |
| GPU full load | 49 W | 39 W | 0.97 V × 41 A ≈ 39 W | 3 W |

Even on an APU where `GFX_P(30)` equals `GFX_V × GFX_I`, pure CPU load drives channel 30 above 40 W because CPU cores and GFX share a power rail; `CPU_P(33)` remains a stub (≤ 6 W). ADL cannot separate CPU and GPU power on APUs.

## Code Behavior (`src/api/power.cpp`)

`power.cpp` reads only sensors verified on `gfx1151`:

1. **Package power**: `ASIC_P(23)`, falling back to `SSPAIRED_ASICPOWER(46)` and `BOARD_POWER(73)` on Windows; `amdgpu` `power1_average` (falling back to `power1_input`) on Linux.
2. **Temperatures**: `T_GFX(28)` (fallback `EDGE(8)`), `HOTSPOT(27)`, `T_CPU(32)`, and `T_SOC(29)` on Windows; `amdgpu` `edge`/`junction` and `k10temp`/`zenpower` `Tctl`/`Tdie` on Linux, accepting values in `[1, 150] °C`.
3. **`GFX_P(30)` / `CPU_P(33)`**: omitted (`gfx_watts` and `cpu_watts` stay `-1`, hidden in the UI).

## Why Standalone CPU Power Is Omitted

True per-domain CPU power on Zen APUs exists only in the SMU or ring-0 RAPL energy MSRs (`0xC001029A` per-core / `0xC001029B` package, `2^-16 J` units). User-space APIs (ADL/ADLX, WMI/EMI on AC-powered mini-PCs, SRUM) either lack CPU power on APUs or lack real-time accuracy, while ring-0 drivers (`AMDRyzenMasterDriver`, `WinRing0`, custom KMDF, or third-party resident tools like HWiNFO64/PawnIO) require administrator/kernel drivers or vulnerable-driver exceptions. Exposing only verified user-space sensors avoids kernel dependencies and fake numbers.

## Sensor Re-Verification Tool

`tools/npuprobe/pmlog.cpp` (Windows, depends only on `KERNEL32`/`USER32`):

```bat
pmlog.exe dump                     :: print all supported sensors (index=value)
pmlog.exe watch 60 pmlog.log       :: sample clocks/activity/power every 250 ms
```

Compare `dump` snapshots across idle, 16-job PowerShell CPU spin (`1..16 | % { Start-Job { while($true){} } }`), and GPU load to check whether a future driver update enables additional valid channels.

---

## Appendix: Decode Cold-Start Attribution — DVFS Frequency Ramp (Measured 2026-11-26)

During the first ~35 seconds after an engine restart or several idle minutes, decode throughput can start ~10% lower (`34 -> 37.1 tok/s` plateau) due to **platform power-management DVFS ramp**, unrelated to engine code, PLE page cache, or missing warmup:

- **Not PLE cold pages**: a second identical seeded request (whose n-gram rows are already cached) shows the same ramp after a 4-minute idle window.
- **Not missing GPU warmup**: even immediately after 13 seconds of ~1900 tok/s GEMM-heavy prefill, decode starts at ~33 tok/s.
- **Confirmed OS power policy**: enabling the Windows High Performance power plan eliminates the ramp immediately (`37.2 tok/s` on the first request after 4 idle minutes).

Per-platform knobs:

- **Windows**: `powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c` (High performance; `381b4222-f694-41f0-9685-ff5bb260df2e` restores Balanced), or click **"Power → Set High Performance"** in the web launcher (`:8729`, Windows-only, hidden when already active, uses `PowrProf` without admin rights).
- **Linux**: `amd_pstate=active` with the `performance` governor, or `echo high | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level` (`auto` restores dynamic DPM).
- **Secondary startup note**: immediately after a **process restart**, a 47.7 GiB `mmap`'d PLE table has a cold OS page cache and incurs ~500–2000 hard faults/s for the first ~1–2K tokens (a few percent on NVMe, self-healing quickly).

Anti-patterns: do not add engine startup warm-decode loops (ineffective against time-driven DVFS policies) or idle keep-alive heartbeats (waste memory bandwidth and package power).

---

## Linux Host Synchronization, Concurrent Verify, and PLE Power Control

On Strix Halo APUs, the Zen 5 CPU CCDs and Radeon 8060S (`gfx1151`) share the package power budget (`PPT`). Host busy-spinning, ROCm signal-thread polling, or per-round worker-thread churn can burn an extra `15–25 W` of package power and push `CPU Tctl` into a high-temperature region. Chip temperature is the acceptance baseline: at or below `100 °C` is normal, and above `100 °C` indicates a real problem; package power is diagnostic only. On Linux, the engine enables four bit-exact host power controls by default:

1. **Blocking device synchronization (`hipDeviceScheduleBlockingSync`)**: during `gfx1151` device initialization on Linux, the engine sets `hipDeviceScheduleBlockingSync` so `hipStreamSynchronize`, `hipDeviceSynchronize`, and synchronous D2H `hipMemcpy` yield to KFD kernel event waits after a brief initial poll instead of spinning a CPU core at 100%. Set `QWENOX_SPIN_SYNC=1` to restore busy-wait polling; Windows keeps its default WDDM scheduling policy and supports opt-in blocking sync via `QWENOX_BLOCKING_SYNC=1`.
2. **Single-segment MTP verify graph replay (`QWENOX_VGRAPH`)**: both Linux and Windows capture per-`P` single-segment HIP Graphs for single-stream MTP verification by default (`QWENOX_VGRAPH=0` forces eager launches). Graph replay collapses ~800 per-round kernel launches and 80 cross-stream `se_st_` event barriers into in-graph hardware dependencies, eliminating ROCm's host-side cross-stream signal-polling spin.
3. **Single-stream shared expert on eager/concurrent verify (`QWENOX_SE_PAR_V`)**: on Linux, parallel `se_st_` shared-expert execution during verify is enabled by default only inside HIP Graph capture (`vg_capturing_`, i.e., single-stream `vgraph`) and disabled by default on eager/concurrent verify (`prefill_chunk_vseg`, `QWENOX_VGRAPH=0`, etc.), running the shared expert inline on `g_str`. This avoids per-layer eager cross-stream `hipStreamWaitEvent` calls that wake ROCm's HSA signal thread to `40–64%` CPU (~`15–20 W`). Set `QWENOX_SE_PAR_V=1` or `0` to override explicitly on either platform.
4. **Zero-thread inline PLE gather for concurrent verify (`P <= 48` / `PleUring` depth 1024)**: Linux `io_uring` rings initialize at depth `1024` (falling back to `256` under tight memlock limits, covering up to `64` rows inline), and the inline `madvise` path covers up to `kVSnapRows = 48` rows. Concurrent verify batches (including `C=4` greedy `P=20` and `C=8`) execute inline on the calling thread without per-round `std::thread` creation or `yield()` spin barriers.

### Linux Measured Baseline (Ryzen AI MAX+ 395 / `gfx1151`, Linux 6.18.20, TheRock 10.1.0, 2026-12-07)

#### Single-Stream Long Context (20K context generating 1800–2400 tokens, steady window `t >= 4 s`)

Model: `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` (`QWENOX_GDN_STATE_BF16=0`, sampled `temperature=0.6, top_p=0.95, top_k=20`):

| Mode & Configuration | Process CPU | Steady `PPT` (Peak) | Steady `CPU Tctl` (Peak) | Steady `GPU edge` | Decode Throughput |
|---|---|---|---|---|---|
| MTP default (blocking sync + `QWENOX_VGRAPH=1`) | `14.8%` | `104.2 W` (`109.0 W`) | `75.8 °C` (`77.1 °C`) | `75.1 °C` | `76.2 tok/s` (`82.2 tok/s` at 2K ctx) |
| MTP spin baseline (`QWENOX_SPIN_SYNC=1 QWENOX_VGRAPH=0`) | `163.5%` | `119.8 W` (`123.0 W`) | `96.8 °C` (`98.0 °C`) | `76.5 °C` | `77.8 tok/s` |
| Serial default (`QWENOX_NOSPEC=1`, blocking sync) | `13.9%` | `111.3 W` (`112.1 W`) | `75.5 °C` (`76.9 °C`) | `75.2 °C` | `74.4 tok/s` (`76.1 tok/s` at 2K ctx) |
| Serial spin baseline (`QWENOX_NOSPEC=1 QWENOX_SPIN_SYNC=1`) | `101.7%` | `112.0 W` (`113.0 W`) | `75.7 °C` (`77.2 °C`) | `75.3 °C` | `74.8 tok/s` |

#### Concurrent Default Baseline (`PARALLEL=4`, `PLE_URING=1`, `QWENOX_DRAFTER=mtp`, `conc_bench.py --max-tokens 700`, `power_guard.py` steady `t >= 2 s`)

| Model & Concurrency | Sampling | Steady `PPT` (Peak) | Process `CPU%` (Signal Thread) | Peak `Tgpu` / `Tcpu` | Aggregate Throughput |
|---|---|---|---|---|---|
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=1` | `temp=0.6` | `104.2 W` (`110.1 W`) | `15.5%` (`6.1%`) | `67.0 / 63.8 °C` | `83.2 tok/s` |
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=2` | `temp=0.6` | `105.5 W` (`108.1 W`) | `23.6%` (`~7%`) | `68.0 / 67.5 °C` | `104.5 tok/s` |
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=4` | `temp=0.6` | `112.6 W` (`118.0 W`) | `24.0%` (`6.8%`) | `80.0 / 75.5 °C` | `142.3 tok/s` |
| `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` `C=4` | `temp=0` (`P=20`) | `112.8 W` (`119.0 W`) | `18.0%` (`3.5%`) | `79.0 / 76.8 °C` | `145.5 tok/s` |
| `qwen4-35b-a3b-ht4.hgn` (GGUF PLE borrow) `C=1` | `temp=0.6` | `100.5 W` (`105.0 W`) | `13.6%` (`5.3%`) | `72.0 / 70.4 °C` | `70.5 tok/s` |
| `qwen4-35b-a3b-ht4.hgn` (GGUF PLE borrow) `C=2` | `temp=0.6` | `106.7 W` (`111.0 W`) | `22.8%` (`6.7%`) | `77.0 / 75.9 °C` | `95.0 tok/s` |
| `qwen4-35b-a3b-ht4.hgn` (GGUF PLE borrow) `C=4` | `temp=0.6` | `110.1 W` (`114.1 W`) | `21.5%` (`5.9%`) | `81.0 / 79.0 °C` | `121.7 tok/s` |

#### Board Firmware `PPT` Limits & Linux `amdgpu` `OD_SCLK` Cap (`2500 MHz` Reference Baseline)

The `2900 MHz` rating of Radeon 8060S (`gfx1151`, 40 CUs) is a light/memory-bound Max Boost Clock. Under `100%`-duty-cycle dense FP16 WMMA prefill (across both 80B `qwen38-flash-next-v2.hgn` and 35B `qwen4-35b-a3b-ht4.hgn`, with host process `CPU%` at only `0–10%`), CMOS dynamic power rises steeply across the `2500 → 2740+ MHz` high-voltage region ($P \propto C \cdot V^2 \cdot f$). Boards with strict `120 W` SMU firmware automatically throttle full-CU WMMA clocks below `~2550 MHz`; however, some Strix Halo mini-PC boards (such as Sixunited `AXB35-02` / BOSGAME BeyondMax in Performance mode) configure sustained `sPPT` / `fPPT` windows around `~150 W` without exposing a sysfs `hwmon` `power1_cap`, allowing long prefill runs to hold `2730–2745 MHz` at `148–149.1 W`. These power readings are diagnostic only, not pass/fail criteria; acceptance is based on chip temperature (`<= 100 °C` normal, `> 100 °C` abnormal).

On Linux hosts with permissive BIOS `PPT` tables, the `amdgpu` max `OD_SCLK` (State 1) can be capped to **`2500 MHz`** (or `2400 MHz` for extra thermal margin) via `pp_od_clk_voltage`. This holds sustained `100%`-GPU `32K` WMMA prefill flat at **`108.8–109.0 W`** without penalizing memory-bandwidth-bound decode; it also eliminates `2900 MHz` high-voltage clock waste while waiting on DRAM, dropping 35B `ht4` single-stream decode (`91–96.7 tok/s` across 20K–30K context) steady `PPT` to **`64–70 W` (`~58 °C`)**. The cap is a thermal/power tuning option, while the acceptance criterion remains chip temperature:

| `OD_SCLK` Cap | Measured Load `SCLK` | Process `CPU%` | Prefill Steady / Peak `PPT` | 35B `ht4` Prefill Throughput | Peak `Tgpu` / `Tcpu` | Status |
|---:|---:|---:|---:|---:|---:|---|
| `1850 MHz` | `1809 MHz` | `0–10%` | `58.1 W` / `59.0 W` | `2436.3 tok/s` (`8K`) | `48.0 / 45.8 °C` | Low-temperature, low-voltage region |
| `2400 MHz` (Cool Balanced) | `2400 MHz` | `0–5%` | `97.1 W` / `98.0 W` | `3076.2 tok/s` (`32K`) / `3100.0 tok/s` (`8K`) | `65.0 / 61.6 °C` | Cool sustained region |
| **`2500 MHz` (Reference)** | **`2500 MHz`** | **`0–5%`** | **`108.8 W` / `109.0 W`** | **`3168.9 tok/s` (`32K`)** | **`68.0 / 62.5 °C`** | **Ample thermal margin** |
| `2600 MHz` | `2600 MHz` | `0–10%` | `120.1 W` / `121.1 W` | `3235.8 tok/s` (`32K`, `+5.2%`) | `74.0 / 67.1 °C` | Higher clock |
| `2900 MHz` (Uncapped) | `2743 MHz` | `4–8%` | `148.0 W` / `149.1 W` | — | `86.0 / 92.1 °C` | Measured peak temperature `92.1 °C` |

(Measured on Sixunited `AXB35-02` / Ryzen AI MAX+ 395 / `gfx1151`, Linux 6.18.20, TheRock 10.1.0, 2026-12-08; `qwen4-35b-a3b-ht4.hgn` with `Q8_0` GGUF PLE borrow, `qwen38-flash-next-v2.hgn` with `ngram.hgn`.)

Immediate setup and boot/resume persistence (auto-matching `0x1002` AMD GPU DRM nodes):

```bash
# Immediately cap max OD_SCLK to 2500 MHz (write r + c and auto to restore default 2900 MHz)
sudo sh -c 'for d in /sys/class/drm/card*/device; do
  [ -f "$d/pp_od_clk_voltage" ] && grep -qi 0x1002 "$d/vendor" 2>/dev/null || continue
  echo manual > "$d/power_dpm_force_performance_level"
  echo "s 1 2500" > "$d/pp_od_clk_voltage"
  echo c > "$d/pp_od_clk_voltage"
done'
```

Persistent `systemd` unit (`/etc/systemd/system/amdgpu-sclk-cap.service`, `systemctl enable --now amdgpu-sclk-cap.service`):

```ini
[Unit]
Description=Cap AMD gfx1151 GPU OD_SCLK to 2500 MHz (thermal tuning)
After=sysinit.target systemd-suspend.service systemd-hibernate.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'for d in /sys/class/drm/card*/device; do [ -f "$d/pp_od_clk_voltage" ] || continue; grep -qi 0x1002 "$d/vendor" 2>/dev/null || continue; echo manual > "$d/power_dpm_force_performance_level"; echo "s 1 2500" > "$d/pp_od_clk_voltage"; echo c > "$d/pp_od_clk_voltage"; done'
ExecStop=/bin/sh -c 'for d in /sys/class/drm/card*/device; do [ -f "$d/pp_od_clk_voltage" ] || continue; grep -qi 0x1002 "$d/vendor" 2>/dev/null || continue; echo r > "$d/pp_od_clk_voltage"; echo c > "$d/pp_od_clk_voltage"; echo auto > "$d/power_dpm_force_performance_level"; done'

[Install]
WantedBy=multi-user.target sleep.target
```

---

## Dedicated Temperature and Power Monitor: `tools/power/power_guard.py`

1. **Purpose**: Monitor `gfx1151` chip temperature (GPU edge/hotspot, CPU Tctl/Tdie, SoC, etc.), while recording package power (`PPT` / `ASIC_P`), GPU load and `SCLK`, and (on Linux) per-process/per-thread `CPU%` as diagnostics; judge whether chip temperature exceeds `100 °C`, fail when it does, and immediately abort the workload when protection is enabled.
2. **Scenarios**: Single-stream and concurrent (`C=1 / C=2 / C=4`) decode, greedy large-`P` verify, long prefill, and mixed workloads across Linux and Windows. Required in final verification for any change touching engine kernels, scheduling, concurrency, KV/MTP/PLE, synchronization policy, or performance optimization.
3. **Prerequisites**: Python 3 standard library only (zero third-party packages). Linux requires `amdgpu` hwmon sysfs temperature channels (`edge`/`junction`) or `k10temp`/`zenpower` for CPU temperature; power channels are optional. Windows requires the AMD driver's `atiadlxx.dll` (or `atiadlxy.dll`) ADL PMLog temperature channels; power channels are optional. The tool returns an error when no temperature reading is available.
4. **Usage** (run from repository root):

```bash
# Instant one-shot sensor snapshot (exit code 2 when chip temperature exceeds temp-limit)
python3 tools/power/power_guard.py --once

# Monitor a running qwenox-engine for 30 s with per-thread CPU attribution
python3 tools/power/power_guard.py --proc-name qwenox-engine --duration 30 --interval 0.25

# Wrap a concurrent benchmark and abort immediately when chip temperature exceeds 100 °C
python3 tools/power/power_guard.py \
  --proc-name qwenox-engine --warmup 2.0 \
  --temp-limit 100 \
  --abort-on-violation --csv build/tmp/power.csv --json build/tmp/power.json \
  -- python3 tools/bench/conc_bench.py --levels 1,2,4 --rpw 1 --max-tokens 700 --temperature 0.6
```

Key flags: `--temp-limit` (default `100` °C; a sampled temperature strictly above this fails, while exactly at the limit is still normal), `--abort-on-violation` (terminate the wrapped command or `--abort-pid` immediately when chip temperature exceeds `--temp-limit`), `--pid` / `--proc-name` (Linux per-thread attribution target). Power is recorded and displayed only and does not affect the verdict.

5. **Verdict & Exit Codes**:
   - `PASS` (`0`): every sample's chip temperature is `<= temp_limit` (default `100 °C`), and the wrapped command exits normally.
   - `FAIL` (`2`): any sample's chip temperature is strictly above `temp_limit`, including before monitoring starts; this is a critical thermal anomaly.
   - `FAIL` (`1`): the temperature check passed but the wrapped command exited non-zero.
   - `ERROR` (`3`): no usable chip temperature reading, so no verdict can be made.
   - Package power does not change the `PASS` / `FAIL` result.
6. **Artifacts & Cleanup**: Prints live lines and summary to stdout only by default; optional `--csv` / `--json` paths are caller-managed (prefer `build/tmp/`). Wrapped child commands are terminated automatically on `--abort-on-violation`, completion, or `SIGINT`/`SIGTERM`, leaving no orphan processes; externally started engine/API services remain managed by their original launcher.
