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

## Linux Host Synchronization and Speculative Verify Power Control

On Strix Halo APUs, the Zen 5 CPU CCDs and Radeon 8060S (`gfx1151`) share the package power budget (`PPT`). Busy-spinning host threads during GPU waits boost 1–2 Zen 5 cores continuously, burning `15–20 W` of extra package power and driving `k10temp` `Tctl` into the `95 °C+` hotspot range. On Linux, the engine enables two bit-exact host power controls by default:

1. **Blocking device synchronization (`hipDeviceScheduleBlockingSync`)**: during `gfx1151` device initialization on Linux, the engine sets `hipDeviceScheduleBlockingSync` so `hipStreamSynchronize`, `hipDeviceSynchronize`, and synchronous D2H `hipMemcpy` yield to KFD kernel event waits after a brief initial poll instead of spinning a CPU core at 100%. Set `QWENOX_SPIN_SYNC=1` to restore busy-wait polling; Windows keeps its default WDDM scheduling policy and supports opt-in blocking sync via `QWENOX_BLOCKING_SYNC=1`.
2. **Single-segment MTP verify graph replay (`QWENOX_VGRAPH`)**: both Linux and Windows capture per-`P` single-segment HIP Graphs for MTP verification by default (`QWENOX_VGRAPH=0` forces eager launches). Graph replay collapses ~800 per-round kernel launches and 80 cross-stream `se_st_` event barriers into in-graph hardware dependencies, eliminating ROCm's host-side cross-stream signal-polling spin.

### Linux Measured Baseline (Ryzen AI MAX+ 395 / `gfx1151`, Linux 6.18.20, TheRock 10.1.0, 2026-12-07)

Model: `Qwen4-35B-A3B-BF16src-HT4R-CAL-MTP4.gguf` (`QWENOX_GDN_STATE_BF16=0`, sampled `temperature=0.6, top_p=0.95, top_k=20`, 20K context generating 1800–2400 tokens, steady-state window `t >= 4 s`):

| Mode & Configuration | Process CPU | Steady `PPT` (Peak) | Steady `CPU Tctl` (Peak) | Steady `GPU edge` | Decode Throughput |
|---|---|---|---|---|---|
| MTP default (blocking sync + `QWENOX_VGRAPH=1`) | `14.8%` | `104.2 W` (`109.0 W`) | `75.8 °C` (`77.1 °C`) | `75.1 °C` | `76.2 tok/s` (`82.2 tok/s` at 2K ctx) |
| MTP spin baseline (`QWENOX_SPIN_SYNC=1 QWENOX_VGRAPH=0`) | `163.5%` | `119.8 W` (`123.0 W`) | `96.8 °C` (`98.0 °C`) | `76.5 °C` | `77.8 tok/s` |
| Serial default (`QWENOX_NOSPEC=1`, blocking sync) | `13.9%` | `111.3 W` (`112.1 W`) | `75.5 °C` (`76.9 °C`) | `75.2 °C` | `74.4 tok/s` (`76.1 tok/s` at 2K ctx) |
| Serial spin baseline (`QWENOX_NOSPEC=1 QWENOX_SPIN_SYNC=1`) | `101.7%` | `112.0 W` (`113.0 W`) | `75.7 °C` (`77.2 °C`) | `75.3 °C` | `74.8 tok/s` |
