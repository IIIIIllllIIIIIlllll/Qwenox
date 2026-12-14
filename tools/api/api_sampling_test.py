#!/usr/bin/env python3
"""Verify HTTP API sampling parameter validation, greedy logit_bias, REPEAT wiring,
and preset-pinned model ids ("<base>-<preset>" in /v1/models and requests)."""

import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request

from api_disconnect_test import CONSOLE_FLAG, free_port, make_tokenizer, wait_for
from api_regression_test import check, get, request


class RecordingFakeEngine:
    """Minimal engine server that records every GEN command line."""

    def __init__(self, port):
        self.port = port
        self.gen_lines = []
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", port))
        self.sock.listen(16)
        self.sock.settimeout(0.2)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while not self.stop_evt.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            with conn:
                f = conn.makefile("rb")
                for raw in f:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    if line == "PING":
                        conn.sendall(b"PONG\n")
                    elif line == "INFO META":
                        conn.sendall(b"M {}\n")
                    elif line == "INFO":
                        # 15 integer fields after "I": f[2]=ctx=4096, f[9]=slots=1, f[14]=repeat_penalties=1
                        conn.sendall(
                            b"I 0 0 4096 0 0 0 0 0 0 1 4096 0 1 4096 1\n"
                        )
                    elif line.startswith("GEN "):
                        parts = line.split()
                        req_id = parts[1]
                        with self.lock:
                            self.gen_lines.append(line)
                        conn.sendall(f"T {req_id} 1065\n".encode())
                        conn.sendall(
                            f"D {req_id} done 1 1 1.0 1.0 0 0 0 0 0\n".encode()
                        )
                    elif line.startswith("X "):
                        pass
        except OSError:
            pass

    def last_gen(self):
        with self.lock:
            return self.gen_lines[-1] if self.gen_lines else ""

    def close(self):
        self.stop_evt.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self.thread.join(timeout=2)


def run_tests(api_binary):
    engine_port, api_port = free_port(), free_port()
    while engine_port == api_port:
        api_port = free_port()
    base = f"http://127.0.0.1:{api_port}"

    with tempfile.TemporaryDirectory(prefix="qwenox-sampling-test-") as td:
        root = Path(td)
        make_tokenizer(root / "tokenizer")
        engine = RecordingFakeEngine(engine_port)
        env = dict(
            os.environ,
            QWENOX_API_TOKCACHE_FILE="",
            QWENOX_API_ADMIN_KEY="",
            QWENOX_API_TOKCACHE="0",
            QWENOX_REQSTAT="0",
            ROPE_FACTOR="1",
        )
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = None
        with (root / "api.log").open("w+", encoding="utf-8") as log:
            try:
                proc = subprocess.Popen(
                    [
                        api_binary,
                        *CONSOLE_FLAG,
                        "--tokenizer",
                        str(root / "tokenizer"),
                        "--engine",
                        f"127.0.0.1:{engine_port}",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(api_port),
                        "--overrides",
                        "",
                        "--model",
                        "test-suffix-model",
                    ],
                    cwd=root,
                    env=env,
                    stdout=log,
                    stderr=log,
                    creationflags=creationflags,
                )

                def api_ready():
                    try:
                        return get(base, "/health")[0] == 200
                    except OSError:
                        return False

                wait_for(api_ready, "api-ready", timeout=10)

                # 1. Greedy request with explicit logit_bias succeeds and sends BIAS without SAMPLE.
                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"prompt": "hi", "max_tokens": 4, "temperature": 0, "logit_bias": {"3": -100}},
                )
                check(status == 200, "greedy-logit-bias-200", raw[:500])
                gline = engine.last_gen()
                check(" SAMPLE " not in gline, "greedy-no-sample", gline)
                check(" BIAS 1 3 -100" in gline, "greedy-has-bias", gline)

                # 2. presence_penalty alone enables unified llama.cpp REPEAT 64 1 window.
                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"prompt": "hi", "max_tokens": 4, "presence_penalty": 0.5},
                )
                check(status == 200, "presence-only-200", raw[:500])
                gline = engine.last_gen()
                check(" PENALTY 0.5 0" in gline, "presence-wire", gline)
                check(" REPEAT 64 1" in gline, "presence-unified-repeat", gline)

                # 3. top_p=0 is accepted and passed through to engine.
                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"prompt": "hi", "max_tokens": 4, "temperature": 0.8, "top_k": 0, "top_p": 0.0},
                )
                check(status == 200, "top-p-zero-200", raw[:500])
                gline = engine.last_gen()
                parts = gline.split()
                si = parts.index("SAMPLE") if "SAMPLE" in parts else -1
                check(
                    si >= 0
                    and abs(float(parts[si + 1]) - 0.8) < 1e-5
                    and parts[si + 2] == "0"
                    and float(parts[si + 3]) == 0.0
                    and float(parts[si + 4]) == 0.0,
                    "top-p-zero-wire",
                    gline,
                )

                # 4. Disabled defaults of unsupported llama.cpp fields are accepted.
                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {
                        "prompt": "hi",
                        "max_tokens": 4,
                        "typical_p": 1.0,
                        "mirostat": 0,
                        "mirostat_tau": 5.0,
                        "mirostat_eta": 0.1,
                        "dry_multiplier": 0.0,
                        "dry_base": 1.75,
                        "dry_allowed_length": 2,
                        "dry_penalty_last_n": 64,
                        "dynatemp_range": 0.0,
                        "dynatemp_exponent": 1.0,
                        "xtc_probability": 0.0,
                        "xtc_threshold": 0.1,
                        "top_n_sigma": -1.0,
                        "adaptive_target": -1.0,
                        "adaptive_decay": 0.9,
                        "min_keep": 0,
                        "samplers": [
                            "penalties",
                            "dry",
                            "top_n_sigma",
                            "top_k",
                            "typ_p",
                            "top_p",
                            "min_p",
                            "xtc",
                            "temperature",
                        ],
                    },
                )
                check(status == 200, "disabled-unsupported-fields-200", raw[:500])

                # 5. Active values of unsupported llama.cpp fields return 400.
                bad_cases = [
                    ("typical_p", {"typical_p": 0.9}),
                    ("typ_p", {"typ_p": 0.8}),
                    ("mirostat", {"mirostat": 2}),
                    ("dry_multiplier", {"dry_multiplier": 0.8}),
                    ("dynatemp_range", {"dynatemp_range": 0.5}),
                    ("xtc_probability", {"xtc_probability": 0.2}),
                    ("top_n_sigma", {"top_n_sigma": 1.0}),
                    ("adaptive_target", {"adaptive_target": 0.5}),
                    ("min_keep", {"min_keep": 1}),
                    ("samplers-reordered", {"samplers": ["temperature", "top_p"]}),
                    ("samplers-unknown", {"samplers": ["penalties", "adaptive_p"]}),
                ]
                for label, extra in bad_cases:
                    payload = {"prompt": "hi", "max_tokens": 4}
                    payload.update(extra)
                    status, _, raw = request(base, "/v1/completions", payload)
                    check(status == 400, f"reject-{label}-400", f"got {status}: {raw[:300]}")

                # 6. The API's stderr REQ start line records the effective
                # sampling exactly as sent on the wire, so a request that
                # omitted every parameter is still accountable.
                status, _, raw = request(base, "/v1/completions", {"prompt": "hi", "max_tokens": 4})
                check(status == 200, "default-sampling-200", raw[:500])

                def start_lines():
                    log.flush()
                    log.seek(0)
                    return [
                        line
                        for line in log.read().splitlines()
                        if line.startswith("REQ ") and " start " in line
                    ]

                def find_start_line(pred, name):
                    found = []

                    def probe():
                        found.clear()
                        found.extend(line for line in start_lines() if pred(line))
                        return bool(found)

                    wait_for(probe, name, timeout=5)
                    return found[0]

                greedy = find_start_line(lambda line: " greedy" in line, "log-greedy-line")
                check(
                    "bias=1" in greedy and "temp=" not in greedy,
                    "log-greedy-fields",
                    greedy,
                )

                presence = find_start_line(lambda line: "penalty=" in line, "log-penalty-line")
                check(
                    "sampled temp=1 top_k=20 top_p=0.95 min_p=0" in presence
                    and "penalty=0.5,0" in presence
                    and "repeat=64,1" in presence,
                    "log-penalty-fields",
                    presence,
                )

                top_p_zero = find_start_line(lambda line: "temp=0.8" in line, "log-top-p-zero-line")
                check(
                    "top_k=0 top_p=0 min_p=0" in top_p_zero,
                    "log-top-p-zero-fields",
                    top_p_zero,
                )

                default = find_start_line(
                    lambda line: re.search(
                        r"sampled temp=1 top_k=20 top_p=0\.95 min_p=0 seed=\d+\(random\)\s*$",
                        line,
                    )
                    is not None,
                    "log-default-sampling-line",
                )
                check(
                    "sampled temp=1 top_k=20 top_p=0.95 min_p=0 seed=" in default,
                    "log-default-sampling-fields",
                    default,
                )

                # 7. Preset-pinned model ids: /v1/models lists "<base>-<preset>"
                # for every preset; such an id applies that preset's table to
                # just this request, while the bare id keeps the live table.
                MODEL = "test-suffix-model"
                for name, table in [
                    (
                        "A",
                        {
                            "temperature": {"mode": "force", "value": 0.1},
                            "top_k": {"mode": "force", "value": 7},
                        },
                    ),
                    ("B", {"temperature": {"mode": "force", "value": 0.9}}),
                ]:
                    status, _, raw = request(base, "/admin/presets", {"name": name, "table": table})
                    check(status == 200, f"preset-{name}-created", f"got {status}: {raw[:300]}")

                status, _, raw = get(base, "/v1/models")
                check(status == 200, "models-200", f"got {status}")
                ids = [m["id"] for m in json.loads(raw)["data"]]
                check(
                    ids == [MODEL, f"{MODEL}-默认", f"{MODEL}-A", f"{MODEL}-B"],
                    "models-preset-ids",
                    repr(ids),
                )

                def check_sample(name, want_temp, want_topk):
                    gline = engine.last_gen()
                    parts = gline.split()
                    si = parts.index("SAMPLE") if "SAMPLE" in parts else -1
                    check(
                        si >= 0
                        and abs(float(parts[si + 1]) - want_temp) < 1e-5
                        and int(parts[si + 2]) == want_topk,
                        name,
                        gline,
                    )

                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"model": f"{MODEL}-A", "prompt": "hi", "max_tokens": 4},
                )
                check(status == 200, "pin-a-200", raw[:500])
                check_sample("pin-a-wire", 0.1, 7)
                check(json.loads(raw)["model"] == f"{MODEL}-A", "pin-a-echo", raw[:300])

                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"model": f"{MODEL}-B", "prompt": "hi", "max_tokens": 4},
                )
                check(status == 200, "pin-b-200", raw[:500])
                check_sample("pin-b-wire", 0.9, 20)
                check(json.loads(raw)["model"] == f"{MODEL}-B", "pin-b-echo", raw[:300])

                # The rewritten fields are reported in the response header.
                header_req = urllib.request.Request(
                    base + "/v1/completions",
                    data=json.dumps(
                        {"model": f"{MODEL}-A", "prompt": "hi", "max_tokens": 4}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(header_req, timeout=20) as resp:
                    ovr_header = resp.headers.get("x-qwenox-overrides", "")
                check(
                    "temperature" in ovr_header and "top_k" in ovr_header,
                    "pin-a-header",
                    ovr_header,
                )

                # The bare id follows the live override table; pinned ids keep
                # using their preset instead.
                status, _, raw = request(
                    base,
                    "/admin/overrides",
                    {"temperature": {"mode": "force", "value": 0.33}},
                )
                check(status == 200, "live-override-200", f"got {status}: {raw[:300]}")
                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"model": MODEL, "prompt": "hi", "max_tokens": 4},
                )
                check(status == 200, "bare-live-200", raw[:500])
                check_sample("bare-live-wire", 0.33, 20)
                check(json.loads(raw)["model"] == MODEL, "bare-live-echo", raw[:300])
                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"model": f"{MODEL}-A", "prompt": "hi", "max_tokens": 4},
                )
                check(status == 200, "pin-a-over-live-200", raw[:500])
                check_sample("pin-a-beats-live", 0.1, 7)

                # Unknown suffixes are not errors: they behave like any unknown
                # model id — live table applies, response reports the served id.
                status, _, raw = request(
                    base,
                    "/v1/completions",
                    {"model": f"{MODEL}-nope", "prompt": "hi", "max_tokens": 4},
                )
                check(status == 200, "unknown-suffix-200", raw[:500])
                check_sample("unknown-suffix-wire", 0.33, 20)
                check(json.loads(raw)["model"] == MODEL, "unknown-suffix-echo", raw[:300])
            except Exception:
                log.flush()
                log.seek(0)
                print(log.read(), file=sys.stderr)
                raise
            finally:
                if proc is not None:
                    proc.terminate()
                    proc.wait(timeout=5)
                engine.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="build/qwenox-api")
    args = ap.parse_args()
    run_tests(args.api)
    print("RESULT PASS")


if __name__ == "__main__":
    main()
