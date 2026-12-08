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


def run_mode(api_binary, fake_engine, root, weights, template="", mode_tag=""):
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
                if weights == "hgn":
                    ov_status, _, ov_raw = get(base, "/admin/overrides")
                    ov_json = json.loads(ov_raw.decode("utf-8"))
                    check(ov_status == 200
                          and ov_json.get("reasoning_effort_profile") == "flash_next"
                          and ov_json.get("reasoning_effort_options") == ["low", "medium", "xhigh"]
                          and ov_json.get("reasoning_effort_default") == "medium",
                          "hgn-overrides-effort-profile", ov_json)
                    p_st, _, p_raw = request(base, "/admin/overrides",
                                             {"reasoning_effort": {"mode": "force", "value": "high"}})
                    p_json = json.loads(p_raw.decode("utf-8"))
                    check(p_st == 200
                          and p_json.get("overrides", {}).get("reasoning_effort", {}).get("value") == "xhigh",
                          "hgn-overrides-high-alias-xhigh", p_json)
                    request(base, "/admin/overrides", {})
                elif weights == "gguf" and mode_tag == "gguf-35b":
                    ov_status, _, ov_raw = get(base, "/admin/overrides")
                    ov_json = json.loads(ov_raw.decode("utf-8"))
                    check(ov_status == 200
                          and ov_json.get("reasoning_effort_profile") == "qwen4_35b"
                          and ov_json.get("reasoning_effort_options") == ["off", "low", "high", "xhigh"]
                          and ov_json.get("reasoning_effort_default") == "high",
                          "35b-overrides-effort-profile", ov_json)
                    h_st, _, h_raw = get(base, "/health")
                    h_json = json.loads(h_raw.decode("utf-8"))
                    check(h_st == 200
                          and h_json.get("reasoning_effort_values") == ["off", "low", "high", "xhigh"]
                          and h_json.get("chat_template", {}).get("effort_profile") == "qwen4_35b",
                          "35b-health-effort-values", h_json)
                    # Static console JS includes 35B effort handling
                    js_st, _, js_raw = get(base, "/app.js")
                    check(js_st == 200 and b"ovr.n_effort_35b" in js_raw and b"qwen4_35b" in js_raw,
                          "35b-console-app-js-updated", js_st)
                    # Accept high/off verbatim, reject medium and conflicting pairs
                    st_hi, _, raw_hi = request(base, "/admin/overrides",
                                               {"reasoning_effort": {"mode": "force", "value": "high"}})
                    j_hi = json.loads(raw_hi.decode("utf-8"))
                    check(st_hi == 200
                          and j_hi.get("overrides", {}).get("reasoning_effort", {}).get("value") == "high",
                          "35b-overrides-accept-high", j_hi)
                    st_off, _, _ = request(base, "/admin/overrides",
                                           {"reasoning_effort": {"mode": "force", "value": "off"}})
                    check(st_off == 200, "35b-overrides-accept-off", st_off)
                    st_med, _, _ = request(base, "/admin/overrides",
                                           {"reasoning_effort": {"mode": "force", "value": "medium"}})
                    check(st_med == 400, "35b-overrides-reject-medium", st_med)
                    st_conf, _, _ = request(base, "/admin/overrides", {
                        "enable_thinking": {"mode": "force", "value": False},
                        "reasoning_effort": {"mode": "force", "value": "high"},
                    })
                    check(st_conf == 400, "35b-overrides-reject-conflict", st_conf)
                    # Force enable_thinking=false reconciles client reasoning_effort=high
                    st_f0, _, _ = request(base, "/admin/overrides",
                                          {"enable_thinking": {"mode": "force", "value": False}})
                    check(st_f0 == 200, "35b-set-force-thinking-off", st_f0)
                    c_st, _, c_raw = request(base, "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": "high", "max_tokens": 4,
                    })
                    check(c_st == 200, "35b-force-thinking-off-reconciles-client-effort", c_raw[:300])
                    prompts = ids_log(engine_port)
                    off_marker = [1024 + ord(c) for c in "EFFORT=off\n"]
                    check(prompts and prompts[-1][:len(off_marker)] == off_marker,
                          "35b-force-thinking-off-prompt", prompts[-1][:20])
                    # Force reasoning_effort=high reconciles client enable_thinking=false
                    request(base, "/admin/overrides",
                            {"reasoning_effort": {"mode": "force", "value": "high"}})
                    c2_st, _, c2_raw = request(base, "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "hi"}],
                        "enable_thinking": False, "max_tokens": 4,
                    })
                    check(c2_st == 200, "35b-force-effort-high-reconciles-client-thinking", c2_raw[:300])
                    prompts = ids_log(engine_port)
                    hi_marker = [1024 + ord(c) for c in "EFFORT=high\n"]
                    check(prompts and prompts[-1][:len(hi_marker)] == hi_marker,
                          "35b-force-effort-high-prompt", prompts[-1][:20])
                    # Default enable_thinking=true yields to explicit client reasoning_effort=off
                    request(base, "/admin/overrides",
                            {"enable_thinking": {"mode": "default", "value": True}})
                    c3_st, _, c3_raw = request(base, "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": "off", "max_tokens": 4,
                    })
                    check(c3_st == 200, "35b-default-thinking-yields-to-client-off", c3_raw[:300])
                    prompts = ids_log(engine_port)
                    check(prompts and prompts[-1][:len(off_marker)] == off_marker,
                          "35b-default-thinking-yields-prompt", prompts[-1][:20])
                    # Cleared overrides: client's own conflict still rejected by template
                    request(base, "/admin/overrides", {})
                    c4_st, _, c4_raw = request(base, "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "hi"}],
                        "enable_thinking": False, "reasoning_effort": "high", "max_tokens": 4,
                    })
                    check(c4_st == 400 and b"Conflicting thinking settings" in c4_raw,
                          "35b-client-conflict-still-400", c4_raw[:300])
                elif weights == "gguf":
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
    template_35b = (
        "{%- set enable_thinking = enable_thinking | default(none) -%}"
        "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
        "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}"
        "{%- endif -%}"
        "{%- if enable_thinking is none -%}"
        "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
        "{%- elif enable_thinking -%}"
        "{%- if reasoning_effort == 'off' -%}"
        "{{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}"
        "{%- endif -%}"
        "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
        "{%- else -%}"
        "{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}"
        "{{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}"
        "{%- endif -%}"
        "{%- set effort = 'off' -%}"
        "{%- endif -%}"
        "EFFORT={{ effort }}\n"
        "{% for message in messages %}{{ message.content }}{% endfor %}"
        "<|im_start|>assistant\n<think>{% if effort == 'off' %}</think>{% endif %}"
    )
    with tempfile.TemporaryDirectory(prefix="qwenox-api-chat-template-") as temporary:
        root = Path(temporary)
        for weights, source, tag in (
            ("hgn", "", "hgn"),
            ("gguf", template, "gguf"),
            ("gguf", template_35b, "gguf-35b"),
            ("gguf", "", "gguf-missing"),
        ):
            path = root / tag
            path.mkdir()
            run_mode(api_binary, fake_engine, path, weights, source, tag)
    print("RESULT PASS")


if __name__ == "__main__":
    main()
