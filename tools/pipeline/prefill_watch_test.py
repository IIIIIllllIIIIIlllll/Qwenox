"""Exercise the serve prefill wait with fake HIP events and real host timers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
WIN = os.name == "nt"


def build(work, cxx):
    parts = ROOT / "src/engine/parts"
    model = (parts / "40_model.inc").read_text(encoding="utf-8")
    stats = (parts / "06_memstats.inc").read_text(encoding="utf-8")

    def section(text, first, end):
        start = text.index(first)
        return text[start:text.index(end, start)]

    (work / "watch_proc.inc").write_text(
        section(stats, "static void memstats_proc(", "#endif"), encoding="utf-8")
    (work / "watch_report.inc").write_text(
        section(model, "static void prefill_report(", "#ifndef MOE_KC"), encoding="utf-8")
    (work / "watch_wait.inc").write_text(
        section(model, "  bool prog_ready(", "  void prog_probe(") +
        section(model, "  void prog_wait(", "  // ---- PLE gather"), encoding="utf-8")
    exe = work / ("watch.exe" if WIN else "watch")
    cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
           "-D_CRT_SECURE_NO_WARNINGS", "-I", str(work), "-I", str(ROOT / "src"),
           str(Path(__file__).with_suffix(".cpp").resolve()), "-o", str(exe)]
    if WIN:
        cmd += [str(ROOT / "src/api/engine_sup.cpp"), "-lws2_32", "-ladvapi32"]
    else:
        cmd += ["-pthread", "-ldl"]
    subprocess.run(cmd, cwd=work, check=True)
    return exe


def check(exe, mode, code, *fields):
    wd = exe.parent / mode
    wd.mkdir()
    env = dict(os.environ, QWENOX_PREFILL_STALL_SEC="30", QWENOX_CRASH_DIR=str(wd),
               QWENOX_CRASH_DUMP="0")
    args = [str(exe), mode]
    if mode in ("retry", "stop"):
        for name in ("MODEL_FILE", "NGRAM_FILE", "MTP", "VISION_FILE", "CVEC",
                     "OVERLAY_FILE", "ENGINE_HOST", "ENGINE_PORT"):
            env.pop(name, None)
        for lib in ("rocblas", "hipblaslt"):
            (wd / "build" / lib / "library").mkdir(parents=True)
        (wd / "stub").touch()
        shutil.copyfile(exe, wd / "build/qwenox-engine-win.exe")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            args.append(str(sock.getsockname()[1]))
    p = subprocess.run(args, cwd=wd, env=env, capture_output=True, timeout=55)
    log = p.stderr.decode(errors="replace")
    if p.returncode != code or not all(f in log for f in fields):
        raise RuntimeError(f"{mode} returned {p.returncode}\n{log}")
    if code and not any("prefill-watch" in f.read_text(errors="replace")
                        for f in wd.glob("crash-watchtest-*.txt")):
        raise RuntimeError(f"{mode}: no crash report\n{log}")
    print("PASS", mode, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "clang++"))
    args = parser.parse_args()
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build", prefix="watch-") as tmp:
        exe = build(Path(tmp), args.cxx)
        cases = [("ok", 0), ("error", 1, "query-error", "hip_error=700 query_layer=47"),
                 ("scan-error", 1, "hip_error=701 query_layer=19"),
                 ("stall", 86, "stall req=59", "timeout req=59 slot=2 base=0 P=8192",
                  "done=11 next=12 kind=gdn stage=hc-in", "cancel=1", "rss_mib="),
                 ("blocked", 86, "timeout req=59", "done=-1 next=0"),
                 ("readback", 86, "timeout req=59", "done=47 next=-1 kind=tail stage=readback")]
        if WIN:
            cases.extend([("retry", 0, "restarted once"), ("stop", 0)])
        with ThreadPoolExecutor(max_workers=len(cases)) as pool:
            jobs = [pool.submit(check, exe, *case) for case in cases]
            for job in jobs:
                job.result()
    print("PREFILL WATCH TEST: PASS")


if __name__ == "__main__":
    main()
