#!/usr/bin/env python3
"""
power_guard.py — Dedicated gfx1151 (Strix Halo) power, thermal, and per-thread
CPU attribution monitoring / guardrail module.

Hardware envelope defaults for gfx1151 hosts:
  - Sustained high-performance design target: 110 W
  - Upper power ceiling: 120 W (sustained >120 W indicates an anomaly / bug)

Backends (Python 3 stdlib only, zero external packages):
  - Linux: amdgpu hwmon (power1_average / power1_input, edge/junction temp,
    gpu_busy_percent, pp_dpm_sclk/freq1_input), k10temp/zenpower (Tctl/Tdie),
    optional intel-rapl energy counters, and /proc/<pid>/task/<tid>/stat for
    process & per-thread CPU% attribution.
  - Windows: ADL PMLog via ctypes (atiadlxx.dll / atiadlxy.dll, matching
    src/api/power.cpp verified sensors: ASIC_P(23) with fallbacks 46/73,
    T_GFX(28)/EDGE(8), HOTSPOT(27), T_SOC(29), T_CPU(32)).

Exit codes:
  0  PASS (or PASS with steady >110 W warning when --strict-steady is off)
  1  FAIL (--strict-steady exceeded, or wrapped command returned non-zero)
  2  FAIL (CRITICAL hardware envelope breach: sustained >120 W or over-temp)
  3  ERROR (power sensor unavailable or runtime error)
"""

import argparse
import collections
import csv
import ctypes
import glob
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Sensor data structure
# ---------------------------------------------------------------------------

class Sample:
    __slots__ = (
        "ts", "elapsed", "ppt_w", "gpu_temp_c", "gpu_hotspot_c",
        "cpu_temp_c", "soc_temp_c", "gpu_busy_pct", "gpu_sclk_mhz",
        "rapl_pkg_w", "proc_pid", "proc_cpu_pct", "proc_threads",
        "top_threads",
    )

    def __init__(self, ts: float, elapsed: float):
        self.ts = ts
        self.elapsed = elapsed
        self.ppt_w: Optional[float] = None
        self.gpu_temp_c: Optional[float] = None
        self.gpu_hotspot_c: Optional[float] = None
        self.cpu_temp_c: Optional[float] = None
        self.soc_temp_c: Optional[float] = None
        self.gpu_busy_pct: Optional[float] = None
        self.gpu_sclk_mhz: Optional[float] = None
        self.rapl_pkg_w: Optional[float] = None
        self.proc_pid: Optional[int] = None
        self.proc_cpu_pct: Optional[float] = None
        self.proc_threads: int = 0
        self.top_threads: List[Tuple[int, str, float]] = []


# ---------------------------------------------------------------------------
# Linux backend (sysfs hwmon + /proc per-thread CPU)
# ---------------------------------------------------------------------------

def _read_text(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_int(path: Optional[str]) -> Optional[int]:
    s = _read_text(path)
    if s is None:
        return None
    try:
        return int(s)
    except ValueError:
        return None


class LinuxSensor:
    def __init__(self):
        self.power_path: Optional[str] = None
        self.gpu_edge_path: Optional[str] = None
        self.gpu_junc_path: Optional[str] = None
        self.gpu_busy_path: Optional[str] = None
        self.gpu_sclk_path: Optional[str] = None
        self.gpu_freq_path: Optional[str] = None
        self.cpu_temp_path: Optional[str] = None
        self.rapl_path: Optional[str] = None
        self._last_rapl_uj: Optional[int] = None
        self._last_rapl_ts: Optional[float] = None
        self.backend_desc: str = "linux-sysfs"
        self._discover()

    @staticmethod
    def _find_temp_by_label(base: str, labels: Tuple[str, ...]) -> Optional[str]:
        wanted = {x.lower() for x in labels}
        for i in range(1, 17):
            lbl = _read_text(os.path.join(base, f"temp{i}_label"))
            inp = os.path.join(base, f"temp{i}_input")
            if lbl and lbl.lower() in wanted and os.path.exists(inp):
                return inp
        return None

    def _discover(self):
        # 1. amdgpu DRM card
        for card in range(8):
            dev = f"/sys/class/drm/card{card}/device"
            vendor = _read_text(os.path.join(dev, "vendor"))
            if not vendor:
                continue
            try:
                if int(vendor, 16) != 0x1002:
                    continue
            except ValueError:
                continue
            hwmon_glob = sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*")))
            for base in hwmon_glob:
                if not self.power_path:
                    for name in ("power1_average", "power1_input"):
                        p = os.path.join(base, name)
                        if os.path.exists(p):
                            self.power_path = p
                            break
                if not self.gpu_edge_path:
                    self.gpu_edge_path = self._find_temp_by_label(base, ("edge",))
                    if not self.gpu_edge_path and os.path.exists(os.path.join(base, "temp1_input")):
                        self.gpu_edge_path = os.path.join(base, "temp1_input")
                if not self.gpu_junc_path:
                    self.gpu_junc_path = self._find_temp_by_label(base, ("junction", "hotspot"))
                if not self.gpu_freq_path and os.path.exists(os.path.join(base, "freq1_input")):
                    self.gpu_freq_path = os.path.join(base, "freq1_input")
            busy = os.path.join(dev, "gpu_busy_percent")
            if os.path.exists(busy):
                self.gpu_busy_path = busy
            sclk = os.path.join(dev, "pp_dpm_sclk")
            if os.path.exists(sclk):
                self.gpu_sclk_path = sclk
            if self.power_path:
                self.backend_desc = f"linux-amdgpu({self.power_path})"
                break

        # 2. CPU temperature (k10temp preferred, fallback zenpower)
        fallback = None
        for base in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            name = _read_text(os.path.join(base, "name"))
            if name not in ("k10temp", "zenpower"):
                continue
            p = self._find_temp_by_label(base, ("Tctl", "Tdie"))
            if not p and os.path.exists(os.path.join(base, "temp1_input")):
                p = os.path.join(base, "temp1_input")
            if not p:
                continue
            if name == "k10temp":
                self.cpu_temp_path = p
                break
            if not fallback:
                fallback = p
        if not self.cpu_temp_path:
            self.cpu_temp_path = fallback

        # 3. Optional RAPL package energy (readable only if permitted)
        rapl = "/sys/class/powercap/intel-rapl:0/energy_uj"
        if _read_int(rapl) is not None:
            self.rapl_path = rapl

    def available(self) -> bool:
        return self.power_path is not None

    def _read_sclk_mhz(self) -> Optional[float]:
        if self.gpu_sclk_path:
            txt = _read_text(self.gpu_sclk_path)
            if txt:
                for line in txt.splitlines():
                    if "*" in line:
                        m = re.search(r"(\d+)\s*Mhz", line, re.IGNORECASE)
                        if m:
                            return float(m.group(1))
        hz = _read_int(self.gpu_freq_path)
        if hz is not None and hz > 0:
            return hz / 1_000_000.0
        return None

    @staticmethod
    def _milli_to_c(v: Optional[int]) -> Optional[float]:
        if v is None:
            return None
        c = v / 1000.0
        return c if 1.0 <= c <= 150.0 else None

    def read(self, s: Sample):
        uw = _read_int(self.power_path)
        if uw is not None and uw >= 0:
            s.ppt_w = uw / 1_000_000.0
        s.gpu_temp_c = self._milli_to_c(_read_int(self.gpu_edge_path))
        s.gpu_hotspot_c = self._milli_to_c(_read_int(self.gpu_junc_path))
        s.cpu_temp_c = self._milli_to_c(_read_int(self.cpu_temp_path))
        busy = _read_int(self.gpu_busy_path)
        if busy is not None and 0 <= busy <= 100:
            s.gpu_busy_pct = float(busy)
        s.gpu_sclk_mhz = self._read_sclk_mhz()
        if self.rapl_path:
            uj = _read_int(self.rapl_path)
            now = s.ts
            if uj is not None:
                if self._last_rapl_uj is not None and self._last_rapl_ts is not None:
                    dt = now - self._last_rapl_ts
                    duj = uj - self._last_rapl_uj
                    if dt > 0 and duj >= 0:
                        s.rapl_pkg_w = (duj / 1_000_000.0) / dt
                self._last_rapl_uj = uj
                self._last_rapl_ts = now


class LinuxProcTracker:
    """Tracks total process CPU% and per-thread CPU% via /proc without external tools."""

    def __init__(self, pid: Optional[int], proc_name: Optional[str]):
        self.fixed_pid = pid
        self.proc_name = proc_name
        self.clk_tck = float(os.sysconf("SC_CLK_TCK"))
        self._cur_pid: Optional[int] = pid
        self._last_ts: Optional[float] = None
        self._last_proc_ticks: Optional[int] = None
        self._last_tid_ticks: Dict[int, int] = {}
        self.tid_cpu_sec: Dict[Tuple[int, str], float] = collections.defaultdict(float)
        self.tid_peak_pct: Dict[Tuple[int, str], float] = collections.defaultdict(float)

    def _find_pid(self) -> Optional[int]:
        if self.fixed_pid is not None:
            return self.fixed_pid if os.path.isdir(f"/proc/{self.fixed_pid}") else None
        if not self.proc_name:
            return None
        if self._cur_pid is not None and os.path.isdir(f"/proc/{self._cur_pid}"):
            comm = _read_text(f"/proc/{self._cur_pid}/comm")
            if comm and self.proc_name in comm:
                return self._cur_pid
        matches: List[int] = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == os.getpid():
                continue
            comm = _read_text(f"/proc/{pid}/comm")
            if comm and self.proc_name in comm:
                matches.append(pid)
                continue
            cmdline = _read_text(f"/proc/{pid}/cmdline")
            if cmdline:
                argv0 = cmdline.split("\x00", 1)[0]
                if os.path.basename(argv0) == self.proc_name:
                    matches.append(pid)
        return max(matches) if matches else None

    @staticmethod
    def _parse_stat_ticks(path: str) -> Optional[Tuple[str, int]]:
        txt = _read_text(path)
        if not txt:
            return None
        lp = txt.find("(")
        rp = txt.rfind(")")
        if lp < 0 or rp < 0 or rp <= lp:
            return None
        comm = txt[lp + 1:rp]
        rest = txt[rp + 2:].split()
        if len(rest) <= 12:
            return None
        try:
            utime = int(rest[11])
            stime = int(rest[12])
            return comm, utime + stime
        except ValueError:
            return None

    def update(self, s: Sample, in_steady: bool):
        pid = self._find_pid()
        if pid != self._cur_pid:
            self._cur_pid = pid
            self._last_ts = None
            self._last_proc_ticks = None
            self._last_tid_ticks.clear()
        if pid is None:
            return
        s.proc_pid = pid
        pt = self._parse_stat_ticks(f"/proc/{pid}/stat")
        if pt is None:
            return
        _, proc_ticks = pt
        now = s.ts
        cur_tids: Dict[int, Tuple[str, int]] = {}
        task_dir = f"/proc/{pid}/task"
        try:
            for tid_s in os.listdir(task_dir):
                if not tid_s.isdigit():
                    continue
                tid = int(tid_s)
                tt = self._parse_stat_ticks(f"{task_dir}/{tid}/stat")
                if tt is not None:
                    cur_tids[tid] = tt
        except OSError:
            pass
        s.proc_threads = len(cur_tids)

        if self._last_ts is not None and self._last_proc_ticks is not None:
            dt = now - self._last_ts
            if dt > 0:
                dp = proc_ticks - self._last_proc_ticks
                if dp >= 0:
                    s.proc_cpu_pct = 100.0 * (dp / self.clk_tck) / dt
                hot: List[Tuple[int, str, float]] = []
                for tid, (tcomm, ticks) in cur_tids.items():
                    prev = self._last_tid_ticks.get(tid)
                    if prev is None:
                        continue
                    dticks = ticks - prev
                    if dticks <= 0:
                        continue
                    tsec = dticks / self.clk_tck
                    tpct = 100.0 * tsec / dt
                    hot.append((tid, tcomm, tpct))
                    if in_steady:
                        key = (tid, tcomm)
                        self.tid_cpu_sec[key] += tsec
                        if tpct > self.tid_peak_pct[key]:
                            self.tid_peak_pct[key] = tpct
                hot.sort(key=lambda x: x[2], reverse=True)
                s.top_threads = hot[:5]

        self._last_ts = now
        self._last_proc_ticks = proc_ticks
        self._last_tid_ticks = {tid: v[1] for tid, v in cur_tids.items()}


# ---------------------------------------------------------------------------
# Windows backend (ADL PMLog via ctypes — mirrors src/api/power.cpp)
# ---------------------------------------------------------------------------

ADL_PMLOG_MAX_SENSORS = 256
ADL_PMLOG_CLK_GFXCLK = 1
ADL_PMLOG_TEMPERATURE_EDGE = 8
ADL_PMLOG_INFO_ACTIVITY_GFX = 17
ADL_PMLOG_ASIC_POWER = 23
ADL_PMLOG_TEMPERATURE_HOTSPOT = 27
ADL_PMLOG_TEMPERATURE_GFX = 28
ADL_PMLOG_TEMPERATURE_SOC = 29
ADL_PMLOG_TEMPERATURE_CPU = 32
ADL_PMLOG_SSPAIRED_ASICPOWER = 46
ADL_PMLOG_BOARD_POWER = 73


class _ADLSingleSensorData(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class _ADLPMLogDataOutput(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_int),
        ("sensors", _ADLSingleSensorData * ADL_PMLOG_MAX_SENSORS),
    ]


class WindowsAdlSensor:
    def __init__(self):
        self._dll = None
        self._ctx = ctypes.c_void_p()
        self._query = None
        self._adapter = -1
        self._malloc_cb = None
        self.backend_desc = "windows-adl-pmlog(unavailable)"
        self._init()

    def _init(self):
        for name in ("atiadlxx.dll", "atiadlxy.dll"):
            try:
                self._dll = ctypes.WinDLL(name)
                break
            except OSError:
                continue
        if not self._dll:
            return
        try:
            msvcrt = ctypes.CDLL("msvcrt")
            msvcrt.malloc.restype = ctypes.c_void_p
            msvcrt.malloc.argtypes = [ctypes.c_size_t]

            cb_type = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_int)

            def _alloc(sz: int):
                return msvcrt.malloc(max(1, sz))

            self._malloc_cb = cb_type(_alloc)

            create2 = self._dll.ADL2_Main_Control_Create
            create2.argtypes = [cb_type, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
            create2.restype = ctypes.c_int

            query = self._dll.ADL2_New_QueryPMLogData_Get
            query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_ADLPMLogDataOutput)]
            query.restype = ctypes.c_int
            self._query = query

            if create2(self._malloc_cb, 1, ctypes.byref(self._ctx)) != 0 or not self._ctx.value:
                self._query = None
                return

            for idx in range(8):
                pm = _ADLPMLogDataOutput()
                pm.size = ctypes.sizeof(pm)
                if query(self._ctx, idx, ctypes.byref(pm)) != 0:
                    continue
                if (pm.sensors[ADL_PMLOG_ASIC_POWER].supported or
                        pm.sensors[ADL_PMLOG_SSPAIRED_ASICPOWER].supported or
                        pm.sensors[ADL_PMLOG_BOARD_POWER].supported):
                    self._adapter = idx
                    self.backend_desc = f"windows-adl-pmlog(adapter={idx})"
                    return
        except Exception:
            self._query = None
            self._adapter = -1

    def available(self) -> bool:
        return self._query is not None and self._adapter >= 0

    @staticmethod
    def _sval(pm: _ADLPMLogDataOutput, idx: int) -> Optional[int]:
        if pm.sensors[idx].supported:
            return int(pm.sensors[idx].value)
        return None

    @classmethod
    def _tval(cls, pm: _ADLPMLogDataOutput, idx: int) -> Optional[float]:
        v = cls._sval(pm, idx)
        return float(v) if (v is not None and 1 <= v <= 150) else None

    def read(self, s: Sample):
        if not self.available():
            return
        pm = _ADLPMLogDataOutput()
        pm.size = ctypes.sizeof(pm)
        if self._query(self._ctx, self._adapter, ctypes.byref(pm)) != 0:
            return
        for idx in (ADL_PMLOG_ASIC_POWER, ADL_PMLOG_SSPAIRED_ASICPOWER, ADL_PMLOG_BOARD_POWER):
            v = self._sval(pm, idx)
            if v is not None and v >= 0:
                s.ppt_w = float(v)
                break
        s.gpu_temp_c = self._tval(pm, ADL_PMLOG_TEMPERATURE_GFX)
        if s.gpu_temp_c is None:
            s.gpu_temp_c = self._tval(pm, ADL_PMLOG_TEMPERATURE_EDGE)
        s.gpu_hotspot_c = self._tval(pm, ADL_PMLOG_TEMPERATURE_HOTSPOT)
        s.cpu_temp_c = self._tval(pm, ADL_PMLOG_TEMPERATURE_CPU)
        s.soc_temp_c = self._tval(pm, ADL_PMLOG_TEMPERATURE_SOC)
        act = self._sval(pm, ADL_PMLOG_INFO_ACTIVITY_GFX)
        if act is not None and 0 <= act <= 100:
            s.gpu_busy_pct = float(act)
        clk = self._sval(pm, ADL_PMLOG_CLK_GFXCLK)
        if clk is not None and clk > 0:
            s.gpu_sclk_mhz = float(clk)


# ---------------------------------------------------------------------------
# Guardrail logic & formatting
# ---------------------------------------------------------------------------

def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    pos = (len(sv) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sv) - 1)
    frac = pos - lo
    return sv[lo] * (1.0 - frac) + sv[hi] * frac


def fmt_opt(v: Optional[float], fmt: str = "{:.1f}", unit: str = "") -> str:
    if v is None:
        return "-"
    return fmt.format(v) + unit


def make_sensor():
    sysname = platform.system()
    if sysname == "Linux":
        return LinuxSensor()
    if sysname == "Windows":
        return WindowsAdlSensor()
    return LinuxSensor()


def terminate_pid(pid: int):
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def run_guard(args: argparse.Namespace) -> int:
    sensor = make_sensor()
    if not sensor.available():
        print(
            f"[power_guard] ERROR: power sensor unavailable ({sensor.backend_desc}). "
            "On Linux check /sys/class/drm/card*/device/hwmon/*/power1_average; "
            "on Windows ensure AMD driver (atiadlxx.dll) is installed.",
            file=sys.stderr,
        )
        return 3

    tracker = None
    if platform.system() == "Linux":
        tracker = LinuxProcTracker(args.pid, None if args.no_proc else args.proc_name)

    if args.once:
        now = time.monotonic()
        s = Sample(now, 0.0)
        sensor.read(s)
        if tracker:
            tracker.update(s, False)
        status = "OK"
        if s.ppt_w is not None and s.ppt_w > args.peak_limit:
            status = "OVER_PEAK"
        elif s.ppt_w is not None and s.ppt_w > args.steady_limit:
            status = "ABOVE_STEADY"
        print(
            f"[power_guard] backend={sensor.backend_desc} "
            f"PPT={fmt_opt(s.ppt_w, '{:.1f}', 'W')} "
            f"GPU={fmt_opt(s.gpu_busy_pct, '{:.0f}', '%')} "
            f"SCLK={fmt_opt(s.gpu_sclk_mhz, '{:.0f}', 'MHz')} "
            f"Tgpu={fmt_opt(s.gpu_temp_c, '{:.1f}', 'C')} "
            f"Tcpu={fmt_opt(s.cpu_temp_c, '{:.1f}', 'C')} "
            f"Tsoc={fmt_opt(s.soc_temp_c, '{:.1f}', 'C')} "
            f"status={status} "
            f"(envelope: steady<={args.steady_limit:.0f}W, peak<={args.peak_limit:.0f}W)"
        )
        return 0

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    child: Optional[subprocess.Popen] = None
    if cmd:
        child = subprocess.Popen(cmd)
        if tracker and args.pid is None and args.track_child:
            tracker.fixed_pid = child.pid

    stop_requested = False

    def _on_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    csv_file = None
    csv_writer = None
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        csv_file = open(args.csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "elapsed_s", "ppt_w", "gpu_busy_pct", "gpu_sclk_mhz",
            "gpu_temp_c", "gpu_hotspot_c", "cpu_temp_c", "soc_temp_c",
            "rapl_pkg_w", "proc_pid", "proc_cpu_pct", "proc_threads", "top_threads",
        ])

    if not args.quiet:
        print(
            f"[power_guard] start backend={sensor.backend_desc} "
            f"interval={args.interval:.2f}s warmup={args.warmup:.1f}s "
            f"steady_limit={args.steady_limit:.0f}W peak_limit={args.peak_limit:.0f}W "
            f"(sustained>={args.over_limit_sec:.1f}s => FAIL) "
            f"temp_limit={args.temp_limit:.0f}C",
            flush=True,
        )

    samples: List[Sample] = []
    t0 = time.monotonic()
    last_print = -1e9
    last_sample_ts = t0
    over_peak_run_s = 0.0
    max_over_peak_run_s = 0.0
    total_over_peak_s = 0.0
    total_over_steady_s = 0.0
    over_temp_run_s = 0.0
    max_over_temp_run_s = 0.0
    peak_breach = False
    temp_breach = False
    aborted_reason: Optional[str] = None
    steady_dur_s = 0.0

    try:
        while not stop_requested:
            now = time.monotonic()
            elapsed = now - t0
            dt = max(0.0, now - last_sample_ts) if samples else 0.0
            last_sample_ts = now

            in_steady = elapsed >= args.warmup
            if in_steady:
                steady_dur_s += dt

            s = Sample(now, elapsed)
            sensor.read(s)
            if tracker:
                tracker.update(s, in_steady)
            samples.append(s)

            # Update continuous violation timers
            if s.ppt_w is not None:
                if s.ppt_w > args.steady_limit:
                    total_over_steady_s += dt
                if s.ppt_w > args.peak_limit:
                    over_peak_run_s += dt
                    total_over_peak_s += dt
                    if over_peak_run_s > max_over_peak_run_s:
                        max_over_peak_run_s = over_peak_run_s
                else:
                    over_peak_run_s = 0.0

            hot_t = max(
                [x for x in (s.cpu_temp_c, s.gpu_temp_c, s.gpu_hotspot_c) if x is not None],
                default=None,
            )
            if hot_t is not None and hot_t >= args.temp_limit:
                over_temp_run_s += dt
                if over_temp_run_s > max_over_temp_run_s:
                    max_over_temp_run_s = over_temp_run_s
            else:
                over_temp_run_s = 0.0

            if over_peak_run_s >= args.over_limit_sec:
                peak_breach = True
            if over_temp_run_s >= args.temp_over_sec:
                temp_breach = True

            top_str = ",".join(f"{tid}:{comm}={pct:.0f}%" for tid, comm, pct in s.top_threads[:3])

            if csv_writer:
                csv_writer.writerow([
                    f"{elapsed:.3f}",
                    "" if s.ppt_w is None else f"{s.ppt_w:.2f}",
                    "" if s.gpu_busy_pct is None else f"{s.gpu_busy_pct:.1f}",
                    "" if s.gpu_sclk_mhz is None else f"{s.gpu_sclk_mhz:.0f}",
                    "" if s.gpu_temp_c is None else f"{s.gpu_temp_c:.1f}",
                    "" if s.gpu_hotspot_c is None else f"{s.gpu_hotspot_c:.1f}",
                    "" if s.cpu_temp_c is None else f"{s.cpu_temp_c:.1f}",
                    "" if s.soc_temp_c is None else f"{s.soc_temp_c:.1f}",
                    "" if s.rapl_pkg_w is None else f"{s.rapl_pkg_w:.2f}",
                    "" if s.proc_pid is None else s.proc_pid,
                    "" if s.proc_cpu_pct is None else f"{s.proc_cpu_pct:.1f}",
                    s.proc_threads,
                    top_str,
                ])

            tag = "OK"
            if s.ppt_w is not None and s.ppt_w > args.peak_limit:
                tag = f"OVER({over_peak_run_s:.1f}s)"
            elif s.ppt_w is not None and s.ppt_w > args.steady_limit:
                tag = "HIGH"
            if hot_t is not None and hot_t >= args.temp_limit:
                tag += "+HOT"

            need_print = (not args.quiet) and (
                (now - last_print >= args.print_every) or
                (s.ppt_w is not None and s.ppt_w > args.peak_limit) or
                peak_breach or temp_breach
            )
            if need_print:
                last_print = now
                line = (
                    f"[t={elapsed:5.1f}s] PPT={fmt_opt(s.ppt_w, '{:5.1f}', 'W')} "
                    f"GPU={fmt_opt(s.gpu_busy_pct, '{:3.0f}', '%')} "
                    f"SCLK={fmt_opt(s.gpu_sclk_mhz, '{:4.0f}', 'MHz')} "
                    f"Tgpu={fmt_opt(s.gpu_temp_c, '{:4.1f}', 'C')} "
                    f"Tcpu={fmt_opt(s.cpu_temp_c, '{:4.1f}', 'C')}"
                )
                if s.proc_cpu_pct is not None:
                    line += f" CPU={s.proc_cpu_pct:5.1f}%({s.proc_threads}t)"
                if s.rapl_pkg_w is not None:
                    line += f" RAPL={s.rapl_pkg_w:4.1f}W"
                if top_str:
                    line += f" top=[{top_str}]"
                line += f" [{tag}]"
                print(line, flush=True)

            # Safety abort on sustained breach
            if args.abort_on_violation and (peak_breach or temp_breach):
                if peak_breach:
                    aborted_reason = (
                        f"sustained PPT > {args.peak_limit:.0f}W for {over_peak_run_s:.1f}s "
                        f"(latest {fmt_opt(s.ppt_w, '{:.1f}', 'W')})"
                    )
                else:
                    aborted_reason = (
                        f"sustained temp >= {args.temp_limit:.0f}C for {over_temp_run_s:.1f}s "
                        f"(latest {fmt_opt(hot_t, '{:.1f}', 'C')})"
                    )
                print(f"[power_guard] ABORT TRIGGERED: {aborted_reason}", file=sys.stderr, flush=True)
                if child is not None and child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        child.kill()
                if args.abort_pid is not None:
                    terminate_pid(args.abort_pid)
                break

            if child is not None and child.poll() is not None:
                break
            if args.duration > 0 and elapsed >= args.duration:
                break

            next_ts = t0 + len(samples) * args.interval
            sleep_s = next_ts - time.monotonic()
            if sleep_s > 0:
                time.sleep(min(sleep_s, args.interval))
    finally:
        if csv_file:
            csv_file.close()
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                child.kill()

    child_rc = child.returncode if child is not None else 0

    # Aggregate statistics (prefer steady window; fallback to all samples if run < warmup)
    steady_samples = [x for x in samples if x.elapsed >= args.warmup]
    used_warmup = len(steady_samples) > 0
    stat_samples = steady_samples if used_warmup else samples

    all_ppt = [x.ppt_w for x in samples if x.ppt_w is not None]
    st_ppt = [x.ppt_w for x in stat_samples if x.ppt_w is not None]
    st_gpu = [x.gpu_busy_pct for x in stat_samples if x.gpu_busy_pct is not None]
    st_sclk = [x.gpu_sclk_mhz for x in stat_samples if x.gpu_sclk_mhz is not None]
    st_tgpu = [x.gpu_temp_c for x in stat_samples if x.gpu_temp_c is not None]
    st_tcpu = [x.cpu_temp_c for x in stat_samples if x.cpu_temp_c is not None]
    st_cpu = [x.proc_cpu_pct for x in stat_samples if x.proc_cpu_pct is not None]

    ppt_avg = sum(st_ppt) / len(st_ppt) if st_ppt else None
    ppt_p50 = percentile(st_ppt, 0.50) if st_ppt else None
    ppt_p95 = percentile(st_ppt, 0.95) if st_ppt else None
    ppt_max = max(all_ppt) if all_ppt else None
    tgpu_avg = sum(st_tgpu) / len(st_tgpu) if st_tgpu else None
    tgpu_max = max(st_tgpu) if st_tgpu else None
    tcpu_avg = sum(st_tcpu) / len(st_tcpu) if st_tcpu else None
    tcpu_max = max(st_tcpu) if st_tcpu else None
    cpu_avg = sum(st_cpu) / len(st_cpu) if st_cpu else None
    cpu_max = max(st_cpu) if st_cpu else None
    gpu_avg = sum(st_gpu) / len(st_gpu) if st_gpu else None
    sclk_avg = sum(st_sclk) / len(st_sclk) if st_sclk else None

    # Top threads averaged over steady window
    top_threads_summary = []
    if tracker and tracker.tid_cpu_sec:
        denom = steady_dur_s if (used_warmup and steady_dur_s > 0.1) else max(0.1, samples[-1].elapsed if samples else 0.1)
        ranked = sorted(tracker.tid_cpu_sec.items(), key=lambda kv: kv[1], reverse=True)[:8]
        for (tid, comm), csec in ranked:
            avg_pct = 100.0 * csec / denom
            peak_pct = tracker.tid_peak_pct.get((tid, comm), avg_pct)
            top_threads_summary.append({
                "tid": tid, "comm": comm,
                "avg_cpu_pct": round(avg_pct, 1),
                "peak_cpu_pct": round(peak_pct, 1),
            })

    # Verdict
    reasons: List[str] = []
    verdict = "PASS"
    rc = 0
    if peak_breach:
        verdict = "FAIL"
        rc = 2
        reasons.append(
            f"sustained PPT > {args.peak_limit:.0f}W for {max_over_peak_run_s:.1f}s "
            f"(limit {args.over_limit_sec:.1f}s, peak {fmt_opt(ppt_max, '{:.1f}', 'W')})"
        )
    if temp_breach:
        verdict = "FAIL"
        rc = 2
        reasons.append(
            f"sustained temperature >= {args.temp_limit:.0f}C for {max_over_temp_run_s:.1f}s"
        )
    if ppt_avg is not None and ppt_avg > args.steady_limit:
        msg = f"steady PPT avg {ppt_avg:.1f}W > {args.steady_limit:.0f}W design target"
        reasons.append(msg)
        if verdict == "PASS":
            if args.strict_steady:
                verdict = "FAIL"
                rc = 1
            else:
                verdict = "WARN"
    if child is not None and child_rc != 0 and rc == 0:
        verdict = "FAIL"
        rc = 1
        reasons.append(f"wrapped command exited with code {child_rc}")

    total_elapsed = samples[-1].elapsed if samples else 0.0
    print("\n================ power_guard summary ================")
    print(f"Verdict        : {verdict}" + (f" ({'; '.join(reasons)})" if reasons else ""))
    if aborted_reason:
        print(f"Safety Abort   : {aborted_reason}")
    print(f"Backend        : {sensor.backend_desc}")
    print(f"Window         : total={total_elapsed:.1f}s ({len(samples)} samples), "
          f"steady={'t>=' + f'{args.warmup:.1f}s' if used_warmup else 'all'} ({len(stat_samples)} samples)")
    print(f"Envelope       : steady<={args.steady_limit:.0f}W, peak<={args.peak_limit:.0f}W "
          f"(sustained>={args.over_limit_sec:.1f}s => FAIL), temp<{args.temp_limit:.0f}C")
    print(
        f"Package PPT    : avg={fmt_opt(ppt_avg, '{:.1f}', 'W')}  p50={fmt_opt(ppt_p50, '{:.1f}', 'W')}  "
        f"p95={fmt_opt(ppt_p95, '{:.1f}', 'W')}  max={fmt_opt(ppt_max, '{:.1f}', 'W')}"
    )
    print(
        f"Over-envelope  : >{args.steady_limit:.0f}W total={total_over_steady_s:.1f}s, "
        f">{args.peak_limit:.0f}W total={total_over_peak_s:.1f}s "
        f"(max_continuous={max_over_peak_run_s:.1f}s)"
    )
    print(
        f"GPU / Thermals : GPU_load={fmt_opt(gpu_avg, '{:.1f}', '%')}  SCLK={fmt_opt(sclk_avg, '{:.0f}', 'MHz')}  "
        f"Tgpu={fmt_opt(tgpu_avg, '{:.1f}', 'C')}(max {fmt_opt(tgpu_max, '{:.1f}', 'C')})  "
        f"Tcpu={fmt_opt(tcpu_avg, '{:.1f}', 'C')}(max {fmt_opt(tcpu_max, '{:.1f}', 'C')})"
    )
    if cpu_avg is not None:
        print(f"Process CPU    : avg={cpu_avg:.1f}%  max={cpu_max:.1f}%  (target={args.pid or args.proc_name})")
    if top_threads_summary:
        print("Top Threads    :")
        for t in top_threads_summary[:6]:
            print(f"  tid={t['tid']:<7d} {t['comm']:<18s} avg={t['avg_cpu_pct']:5.1f}%  peak={t['peak_cpu_pct']:5.1f}%")
    print("=====================================================", flush=True)

    if args.json:
        summary = {
            "verdict": verdict,
            "exit_code": rc,
            "reasons": reasons,
            "aborted_reason": aborted_reason,
            "backend": sensor.backend_desc,
            "duration_s": round(total_elapsed, 2),
            "samples": len(samples),
            "steady_samples": len(stat_samples),
            "limits": {
                "steady_w": args.steady_limit,
                "peak_w": args.peak_limit,
                "over_limit_sec": args.over_limit_sec,
                "temp_c": args.temp_limit,
            },
            "ppt_w": {
                "avg": None if ppt_avg is None else round(ppt_avg, 2),
                "p50": None if ppt_p50 is None else round(ppt_p50, 2),
                "p95": None if ppt_p95 is None else round(ppt_p95, 2),
                "max": None if ppt_max is None else round(ppt_max, 2),
                "over_steady_s": round(total_over_steady_s, 2),
                "over_peak_total_s": round(total_over_peak_s, 2),
                "over_peak_max_continuous_s": round(max_over_peak_run_s, 2),
            },
            "gpu_busy_avg_pct": None if gpu_avg is None else round(gpu_avg, 1),
            "gpu_sclk_avg_mhz": None if sclk_avg is None else round(sclk_avg, 0),
            "gpu_temp_c": {"avg": None if tgpu_avg is None else round(tgpu_avg, 1),
                           "max": None if tgpu_max is None else round(tgpu_max, 1)},
            "cpu_temp_c": {"avg": None if tcpu_avg is None else round(tcpu_avg, 1),
                           "max": None if tcpu_max is None else round(tcpu_max, 1)},
            "proc_cpu_pct": {"avg": None if cpu_avg is None else round(cpu_avg, 1),
                             "max": None if cpu_max is None else round(cpu_max, 1)},
            "top_threads": top_threads_summary,
            "child_exit_code": child_rc if child is not None else None,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="gfx1151 power, thermal, and per-thread CPU guardrail monitor."
    )
    p.add_argument("--once", action="store_true", help="Print one sensor snapshot and exit.")
    p.add_argument("--duration", type=float, default=0.0,
                   help="Monitoring duration in seconds (0 = until wrapped command exits or Ctrl+C).")
    p.add_argument("--interval", type=float, default=0.25,
                   help="Sampling interval in seconds (default: 0.25).")
    p.add_argument("--print-every", type=float, default=1.0,
                   help="Live console print cadence in seconds (default: 1.0).")
    p.add_argument("--warmup", type=float, default=3.0,
                   help="Initial warmup seconds excluded from steady-state averages (default: 3.0).")
    p.add_argument("--steady-limit", type=float, default=110.0,
                   help="gfx1151 sustained high-performance PPT target in W (default: 110).")
    p.add_argument("--peak-limit", type=float, default=120.0,
                   help="gfx1151 upper PPT ceiling in W; sustained breach triggers FAIL (default: 120).")
    p.add_argument("--over-limit-sec", type=float, default=3.0,
                   help="Continuous seconds above --peak-limit that triggers FAIL/abort (default: 3.0).")
    p.add_argument("--temp-limit", type=float, default=95.0,
                   help="Thermal guard limit in Celsius (default: 95).")
    p.add_argument("--temp-over-sec", type=float, default=5.0,
                   help="Continuous seconds >= --temp-limit that triggers FAIL/abort (default: 5.0).")
    p.add_argument("--strict-steady", action="store_true",
                   help="Exit with code 1 if steady-state PPT average exceeds --steady-limit.")
    p.add_argument("--abort-on-violation", action="store_true",
                   help="Terminate wrapped command (or --abort-pid) immediately on sustained >peak-limit or over-temp.")
    p.add_argument("--abort-pid", type=int, default=None,
                   help="Optional external PID to send SIGTERM when --abort-on-violation triggers.")
    p.add_argument("--pid", type=int, default=None,
                   help="Target process PID for Linux /proc CPU & per-thread attribution.")
    p.add_argument("--proc-name", type=str, default="qwenox-engine",
                   help="Target process name to auto-discover on Linux (default: qwenox-engine).")
    p.add_argument("--no-proc", action="store_true",
                   help="Disable process/thread CPU attribution.")
    p.add_argument("--track-child", action="store_true",
                   help="Track the wrapped command PID directly instead of --proc-name.")
    p.add_argument("--csv", type=str, default=None, help="Write per-sample CSV log to path.")
    p.add_argument("--json", type=str, default=None, help="Write summary JSON to path.")
    p.add_argument("--quiet", action="store_true", help="Suppress periodic lines; print summary only.")
    p.add_argument("cmd", nargs=argparse.REMAINDER,
                   help="Optional workload command after '--' to run under power guard.")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.once and args.duration == 0.0 and not args.cmd:
        args.duration = 15.0
    return run_guard(args)


if __name__ == "__main__":
    sys.exit(main())
