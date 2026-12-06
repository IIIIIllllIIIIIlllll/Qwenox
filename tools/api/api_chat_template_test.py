#!/usr/bin/env python3
"""Verify HGN/GGUF template routing and missing-GGUF-template rejection."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

from api_disconnect_test import CONSOLE_FLAG, free_port, make_tokenizer, wait_for
from api_regression_test import check, get, request


def ids_log(engine_port):
    with socket.create_connection(("127.0.0.1", engine_port), timeout=2) as conn:
        conn.sendall(b"IDSLOG\n")
        return json.loads(conn.makefile("rb").readline())


def run_mode(api_binary, fake_engine, root, weights, template=""):
    engine_port, api_port = free_port(), free_port()
    while engine_port == api_port:
        api_port = free_port()
    base = f"http://127.0.0.1:{api_port}"
    make_tokenizer(root / "tokenizer")
    template_path = root / "chat_template.jinja"
    template_path.write_text(template, encoding="utf-8")
    children = []
    env = dict(os.environ, QWENOX_API_TOKCACHE_FILE="", QWENOX_API_ADMIN_KEY="",
               QWENOX_API_TOKCACHE="0", QWENOX_REQSTAT="0", ROPE_FACTOR="1")
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with (root / "test.log").open("w+", encoding="utf-8") as log:
        try:
            command = [sys.executable, fake_engine, "--port", str(engine_port),
                       "--weights", weights, "--chat-template-file", str(template_path)]
            children.append(subprocess.Popen(command, cwd=root, stdout=log, stderr=log,
                                             creationflags=creationflags))

            def engine_ready():
                try:
                    with socket.create_connection(("127.0.0.1", engine_port), timeout=0.1):
                        return True
                except OSError:
                    return False

            wait_for(engine_ready, "fake-engine-ready")
            event_log_path = root / "logs" / "api-events.jsonl"
            children.append(subprocess.Popen(
                [api_binary, *CONSOLE_FLAG, "--tokenizer", str(root / "tokenizer"),
                 "--engine", f"127.0.0.1:{engine_port}", "--host", "127.0.0.1",
                 "--port", str(api_port), "--overrides", "",
                 "--event-log", str(event_log_path)],
                cwd=root, env=env, stdout=log, stderr=log, creationflags=creationflags))

            def api_ready():
                try:
                    return get(base, "/health")[0] == 200
                except OSError:
                    return False

            wait_for(api_ready, "api-ready", timeout=10)
            chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
            status, _, raw = request(base, "/v1/chat/completions", chat)
            if weights == "gguf" and not template:
                check(status == 503 and b"may be abnormal" in raw,
                      "missing-template-chat-503", raw[:500])
                status, _, raw = request(base, "/v1/responses", {"input": "hi"})
                check(status == 503, "missing-template-responses-503", raw[:500])
                status, _, raw = request(base, "/v1/messages/count_tokens", chat)
                check(status == 503, "missing-template-count-503", raw[:500])
            else:
                check(status == 200, f"{weights}-chat-200", raw[:500])
                if weights == "gguf":
                    prompts = ids_log(engine_port)
                    marker = [1024 + ord(c) for c in "GGUF-MARKER\n"]
                    check(prompts and prompts[0][:len(marker)] == marker,
                          "gguf-embedded-template-used", prompts[:1])
                    bad_chat = {
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "system", "content": "late system"},
                        ],
                        "max_tokens": 4,
                    }
                    b_status, _, b_raw = request(base, "/v1/chat/completions", bad_chat)
                    b_json = json.loads(b_raw.decode("utf-8"))
                    check(b_status == 400 and b_json.get("error", {}).get("code") == "chat_template_error"
                          and "System message must be at the beginning." in b_json.get("error", {}).get("message", "")
                          and "[chat_template:gguf]" in b_json.get("error", {}).get("message", ""),
                          "gguf-template-error-400-attribution", b_raw[:500])
                    h_status, _, h_raw = get(base, "/health")
                    h_json = json.loads(h_raw.decode("utf-8"))
                    ev = h_json.get("events", {})
                    check(h_status == 200 and ev.get("error_count") == 1
                          and ev.get("chat_template_errors") == 1
                          and ev.get("latest_category") == "chat_template"
                          and ev.get("latest_source") == "gguf",
                          "health-events-summary", ev)
                    l_status, _, l_raw = get(base, "/logs?category=chat_template")
                    l_json = json.loads(l_raw.decode("utf-8"))
                    entries = l_json.get("entries", [])
                    check(l_status == 200 and len(entries) == 1
                          and entries[0].get("endpoint") == "/v1/chat/completions"
                          and entries[0].get("source") == "gguf"
                          and entries[0].get("status") == 400
                          and "System message must be at the beginning." in entries[0].get("message", ""),
                          "logs-endpoint-entry", l_json)
                    log_file = root / "logs" / "api-events.jsonl"
                    check(log_file.is_file(), "eventlog-file-created", str(log_file))
                    disk_lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                    check(len(disk_lines) == 1 and disk_lines[0].get("category") == "chat_template",
                          "eventlog-file-jsonl", disk_lines)
                    c_status, _, c_raw = request(base, "/admin/logs/clear", {})
                    check(c_status == 200, "logs-clear-200", c_raw[:300])
                    l2_status, _, l2_raw = get(base, "/logs")
                    l2_json = json.loads(l2_raw.decode("utf-8"))
                    check(l2_status == 200 and l2_json.get("total") == 0
                          and l2_json.get("summary", {}).get("error_count") == 0,
                          "logs-cleared-empty", l2_json)
            status, _, raw = request(base, "/v1/completions",
                                     {"prompt": "hi", "max_tokens": 4})
            check(status == 200, f"{weights}-raw-completion-unaffected", raw[:500])
            log.flush()
            log.seek(0)
            logs = log.read()
            if weights == "gguf" and not template:
                check("may be abnormal" in logs, "missing-template-log")
            elif weights == "gguf":
                check("chat template: GGUF embedded" in logs, "gguf-template-log")
            else:
                check("chat template: internal (HGN weights)" in logs, "hgn-template-log")
        except Exception:
            log.flush()
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            for child in reversed(children):
                child.terminate()
                child.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    args = parser.parse_args()
    api_binary = str(Path(args.api).resolve())
    fake_engine = str(Path(__file__).with_name("api_fake_engine.py").resolve())
    template = (
        "GGUF-MARKER\n"
        "{% for message in messages %}"
        "{% if not loop.first and message.role == 'system' %}"
        "{{ raise_exception('System message must be at the beginning.') }}"
        "{% endif %}"
        "{{ message.content }}"
        "{% endfor %}<|im_start|>assistant\n<think>"
    )
    with tempfile.TemporaryDirectory(prefix="qwenox-api-chat-template-") as temporary:
        root = Path(temporary)
        for weights, source in (("hgn", ""), ("gguf", template), ("gguf", "")):
            name = weights + ("-missing" if weights == "gguf" and not source else "")
            path = root / name
            path.mkdir()
            run_mode(api_binary, fake_engine, path, weights, source)
    print("RESULT PASS")


if __name__ == "__main__":
    main()
