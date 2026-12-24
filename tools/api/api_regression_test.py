#!/usr/bin/env python3
"""Front-end regression checks against the deterministic api_fake_engine.py."""
import argparse
import base64
import json
import socket
import threading
import time
import urllib.error
import urllib.request


def request(base, path, body):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            return response.status, response.headers.get("content-type", ""), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("content-type", ""), error.read()


def get(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=20) as response:
            return response.status, response.headers.get("content-type", ""), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("content-type", ""), error.read()


def check(condition, name, detail=""):
    if not condition:
        raise AssertionError(f"{name}: {detail}")
    print(f"PASS {name}")


def parse_sse(raw):
    events = []
    for frame in raw.decode("utf-8").split("\n\n"):
        if not frame:
            continue
        if frame.startswith(":"):
            continue  # SSE keep-alive comment while a request is queued.
        check(frame.startswith("data: "), "sse-frame-prefix", frame[:60])
        payload = frame[6:]
        events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def parse_anthropic_sse(raw):
    comments = []
    events = []
    for frame in raw.decode("utf-8").split("\n\n"):
        if not frame:
            continue
        lines = frame.split("\n")
        if all(line.startswith(":") for line in lines):
            comments.extend(lines)
            continue
        event_name = None
        data_lines = []
        for line in lines:
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data_lines.append(line[6:])
        check(event_name is not None and len(data_lines) == 1,
              "anthropic-sse-frame", frame[:120])
        events.append((event_name, json.loads(data_lines[0])))
    return comments, events


def engine_command(engine, command):
    host, port = engine.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=2) as conn:
        conn.sendall((command + "\n").encode("ascii"))
        with conn.makefile("rb") as reader:
            return reader.readline()


def bias_log(engine):
    return json.loads(engine_command(engine, "BIASLOG"))


def run_repeat_checks(base, engine, slots):
    status, _, raw = get(base, "/health")
    health = json.loads(raw)
    supported = health.get("supported", [])
    implemented = health.get("sampling", {}).get("implemented", [])
    check(status == 200 and all(k in supported and k in implemented
                               for k in ("repeat_last_n", "repeat_penalty", "repetition_penalty")),
          "repeat-health-declarations", raw[:600])

    invalid = [
        ("repeat-last-n-too-small", {"repeat_last_n": -2}),
        ("repeat-last-n-too-large", {"repeat_last_n": 2147483648}),
        ("repeat-last-n-type", {"repeat_last_n": 1.5}),
        ("repeat-penalty-zero", {"repeat_penalty": 0}),
        ("repeat-penalty-negative", {"repeat_penalty": -1}),
        ("repeat-penalty-subnormal", {"repeat_penalty": 1e-40}),
        ("repeat-penalty-type", {"repeat_penalty": "bad"}),
        ("repetition-penalty-zero", {"repetition_penalty": 0}),
        ("repetition-penalty-conflict", {"repeat_penalty": 1.1, "repetition_penalty": 1.2}),
    ]
    for name, fields in invalid:
        body = {"prompt": "x", "temperature": 0, "max_tokens": 2, **fields}
        status, _, raw = request(base, "/v1/completions", body)
        check(status == 400 and "error" in json.loads(raw), name, raw[:300])

    if not engine:
        print("SKIP repeat wire checks (no --engine)")
        return
    try:
        probe = bias_log(engine)
        if not isinstance(probe, list):
            raise ValueError("BIASLOG did not return a list")
    except (OSError, ValueError) as error:
        print(f"SKIP repeat wire checks (fake engine log unavailable: {error})")
        return

    def wire_case(name, path, body, expected):
        bias_log(engine)  # drop earlier GEN records
        status, _, raw = request(base, path, body)
        log = bias_log(engine)
        check(status == 200 and len(log) == 1 and log[0].get("repeat") == expected,
              name, {"status": status, "response": raw[:300], "gen": log})

    wire_case("repeat-default-omitted", "/v1/completions", {
        "prompt": "x", "temperature": 0, "max_tokens": 2,
    }, None)
    wire_case("repeat-unified-with-presence-frequency", "/v1/completions", {
        "prompt": "x", "temperature": 0, "max_tokens": 2,
        "presence_penalty": 0.25, "frequency_penalty": 0.5,
    }, [64, 1.0])
    wire_case("repeat-repetition-penalty-alias", "/v1/completions", {
        "prompt": "x", "temperature": 0.75, "seed": 7, "max_tokens": 2,
        "repetition_penalty": 1.25,
    }, [64, 1.25])
    wire_case("repeat-explicit-completions", "/v1/completions", {
        "prompt": "x", "temperature": 0.75, "seed": 7, "max_tokens": 2,
        "repeat_last_n": 32, "repeat_penalty": 1.25,
    }, [32, 1.25])
    wire_case("repeat-explicit-neutral-greedy-chat", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}], "enable_thinking": False,
        "temperature": 0, "max_tokens": 2, "repeat_penalty": 1.0,
    }, [64, 1.0])
    wire_case("repeat-zero-responses", "/v1/responses", {
        "input": "hi", "temperature": 0, "max_output_tokens": 2, "repeat_last_n": 0,
    }, [0, 1.0])
    wire_case("repeat-full-history-anthropic", "/v1/messages", {
        "messages": [{"role": "user", "content": "hi"}], "enable_thinking": False,
        "temperature": 0, "max_tokens": 2, "repeat_last_n": -1, "repeat_penalty": 1.25,
    }, [-1, 1.25])

    try:
        table = {
            "repeat_last_n": {"mode": "default", "value": 16},
            "repeat_penalty": {"mode": "force", "value": 1.25},
        }
        status, _, raw = request(base, "/admin/overrides", table)
        check(status == 200, "repeat-override-set", raw[:400])
        wire_case("repeat-override-injected", "/v1/completions", {
            "prompt": "x", "temperature": 0, "max_tokens": 2,
        }, [16, 1.25])
        wire_case("repeat-override-force-replaces-alias", "/v1/completions", {
            "prompt": "x", "temperature": 0, "max_tokens": 2,
            "repetition_penalty": 1.1,
        }, [16, 1.25])
        status, _, raw = request(base, "/admin/overrides", {
            "repeat_penalty": {"mode": "default", "value": 1.25},
        })
        check(status == 200, "repeat-override-default-set", raw[:400])
        wire_case("repeat-override-default-keeps-alias", "/v1/completions", {
            "prompt": "x", "temperature": 0, "max_tokens": 2,
            "repetition_penalty": 1.125,
        }, [64, 1.125])
        status, _, raw = request(base, "/admin/overrides", {
            "repeat_penalty": {"mode": "force", "value": 0},
        })
        check(status == 400, "repeat-override-positive-validation", raw[:300])
        status, _, raw = request(base, "/admin/overrides", {
            "repeat_penalty": {"mode": "force", "value": 1e-40},
        })
        check(status == 400, "repeat-override-subnormal-validation", raw[:300])
    finally:
        request(base, "/admin/overrides", {})

    if slots != 1:
        print("SKIP repeat mixed-INFO checks (requires --slots 1)")
        return

    def set_support(value):
        check(engine_command(engine, f"SETREPEAT {value}").strip() == b"OK",
              f"repeat-fake-info-{value}")

    def default_body(seed=None):
        body = {"prompt": "x", "temperature": 0, "max_tokens": 2}
        if seed is not None:
            body["seed"] = seed
            body["temperature"] = 1
        return body

    # A fresh generation connection re-reads INFO. Once it reports an old
    # engine, explicit repeat fails before GEN while legacy requests still run.
    set_support(0)
    status, _, raw = request(base, "/v1/completions", default_body(424242))
    check(status == 502, "repeat-mixed-disconnect-to-old", raw[:300])
    status, _, raw = request(base, "/v1/completions", default_body())
    check(status == 200, "repeat-mixed-old-info-probed", raw[:300])
    bias_log(engine)
    status, _, raw = request(base, "/v1/completions",
                             dict(default_body(), repeat_last_n=64))
    check(status == 502 and not bias_log(engine), "repeat-old-engine-502-before-gen", raw[:400])
    status, _, raw = request(base, "/v1/completions", default_body())
    check(status == 200, "repeat-old-engine-legacy-request-unaffected", raw[:300])

    set_support(1)
    status, _, raw = request(base, "/v1/completions", default_body(424242))
    check(status == 502, "repeat-mixed-disconnect-to-new", raw[:300])
    status, _, raw = request(base, "/v1/completions", default_body())
    check(status == 200, "repeat-mixed-new-info-probed", raw[:300])
    wire_case("repeat-new-engine-accepted-after-reprobe", "/v1/completions",
              dict(default_body(), repeat_penalty=1.25), [64, 1.25])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:18731")
    parser.add_argument("--slots", type=int, default=1,
                        help="the fake engine's --slots (concurrent generations)")
    parser.add_argument("--engine", default="127.0.0.1:18730",
                        help="fake engine host:port for GEN wire checks; empty = skip")
    args = parser.parse_args()

    tiny_png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8A"
        "AQUBAScY42YAAAAASUVORK5CYII="
    )
    tiny_png_url = "data:image/png;base64," + tiny_png
    # 与 vision_test.cpp 共用的4×4纹理，无需 Pillow 运行时依赖。
    tiny_webps = [
        ("VP8有损", (
            "UklGRlYAAABXRUJQVlA4IEoAAACwAQCdASoEAAQAAUAmJagCdAEO+KbQAP3HBM/f6OT0j9jWC6C/m0SP"
            "N/onDHyNsQoYcUHb5Gsy/mS7LvuHe9nIziE/gc0vKBKAAA=="
        )),
        ("VP8L无损", (
            "UklGRmwAAABXRUJQVlA4TF8AAAAvA8AAAH9gkG0kheOYyB/d8zzIZ2xqIkmK7gUc4GBD/GsZIdSFSiJJ"
            "cvjFD3Txi3j/UkbD4fmP/AroDAAA0BmAuZcSJXeMEiX7nq8PBAEQA0qUuJGjRIkCVxH9DzMTegA="
        )),
        ("VP8L透明", (
            "UklGRngAAABXRUJQVlA4TGsAAAAvA8AAEH9gkG0kheOYyB/d8zzIZ2xqIkmK7gUc4GBD/GsZIdSFSiJJ"
            "cvjFD3Txi3j/UkbDYQMBy9BszX7NNBP5NcCdGWAAgM4UYO59pSnljp1SlLrv6esXBAEQA0qUuJGjRIkC"
            "VxH9DzMTegA="
        )),
        ("VP8X+ALPH透明", (
            "UklGRpIAAABXRUJQVlA4WAoAAAAQAAAAAwAAAwAAQUxQSA8AAAABEAgQ0qQ5txERgd2I3QgAVlA4IFwA"
            "AAAwAgCdASoEAAQAAUAmJbACdEyATaADX/BngAD9xwTP3+jk9I/Y1gugv5tCT/M7fzp/+LUud3cunb4d"
            "o5MVEXy6vxO/Q3wA/8uP3AHuZM/7MNz9ef/TXW8X0MAAAA=="
        )),
    ]

    status, _, raw = get(args.base, "/memory")
    memory = json.loads(raw)
    check(status == 200 and memory["device_current_bytes"] == 100 and
          memory["registered_mmap_bytes"] == 200 and
          memory["gpu_accessible_committed_bytes"] == 310,
          "engine-memory", raw[:500])

    invalid = [
        ("temperature-type", "/v1/completions", {"prompt": "x", "temperature": "bad"}),
        ("top-k-type", "/v1/completions", {"prompt": "x", "top_k": "bad"}),
        ("stream-options-type", "/v1/completions", {"prompt": "x", "stream": True, "stream_options": "bad"}),
        ("stream-logprobs-rejected", "/v1/completions", {"prompt": "x", "stream": True, "logprobs": True}),
        ("budget-conflict", "/v1/completions", {"prompt": "x", "max_tokens": 2, "max_output_tokens": 3}),
        ("responses-input-type", "/v1/responses", {"input": 7}),
        ("responses-instructions-type", "/v1/responses", {"input": "x", "instructions": 7}),
        ("responses-reasoning-type", "/v1/responses", {"input": "x", "reasoning": "high"}),
        ("responses-effort-type", "/v1/responses", {"input": "x", "reasoning": {"effort": 7}}),
        ("responses-tools-type", "/v1/responses", {"input": "x", "tools": {}}),
        ("responses-malformed-image", "/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}]}),
        ("responses-image-file-id", "/v1/responses", {"input": [{"type": "input_image", "file_id": "file_123"}]}),
        ("chat-http-image", "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}]}]}),
        ("chat-video", "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "input_video", "video_url": tiny_png_url}]}]}),
    ]
    for name, path, body in invalid:
        status, _, raw = request(args.base, path, body)
        payload = json.loads(raw)
        check(status == 400 and "error" in payload, name, raw[:200])

    run_repeat_checks(args.base, args.engine, args.slots)

    status, _, raw = request(args.base, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "enable_thinking": False,
        "temperature": 0,
        "max_tokens": 4,
    })
    message = json.loads(raw)["choices"][0]["message"]
    check(status == 200 and message["content"] == "Hi" and message["reasoning_content"] == "",
          "thinking-disabled-content", raw[:300])

    vision_chat = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": tiny_png_url}},
            {"type": "text", "text": "describe"},
        ]}],
        "enable_thinking": False,
        "temperature": 0,
        "max_tokens": 4,
    }
    vision_response = {
        "input": [
            {"type": "input_image", "image_url": tiny_png_url},
            {"type": "input_text", "text": "describe"},
        ],
        "enable_thinking": False,
        "temperature": 0,
        "max_output_tokens": 4,
    }
    image_cases = [("PNG", tiny_png_url, True)] + [
        (name, "data:image/webp;base64," + encoded, True)
        for name, encoded in tiny_webps
    ]
    valid_webp_url = "data:image/webp;base64," + tiny_webps[0][1]
    truncated_webp = base64.b64encode(base64.b64decode(tiny_webps[0][1])[:-8]).decode("ascii")
    # 合法base64中的损坏容器、截断图均应400，随后逐接口验证恢复。
    image_cases.extend([
        ("损坏WebP", "data:image/webp;base64,UklGRgQAAABXRUJQ", False),
        ("损坏后有效WebP", valid_webp_url, True),
        ("截断WebP", "data:image/webp;base64," + truncated_webp, False),
        ("截断后有效WebP", valid_webp_url, True),
    ])
    for name, image_url, valid in image_cases:
        vision_chat["messages"][0]["content"][0]["image_url"]["url"] = image_url
        vision_response["input"][0]["image_url"] = image_url
        if not valid:
            for endpoint, path, body in [
                ("Chat", "/v1/chat/completions", vision_chat),
                ("Responses", "/v1/responses", vision_response),
            ]:
                status, content_type, raw = request(args.base, path, body)
                payload = json.loads(raw)
                check(status == 400 and "application/json" in content_type and
                      "error" in payload, f"{name} {endpoint}拒绝", raw[:500])
            continue

        status, content_type, raw = request(args.base, "/v1/chat/completions", vision_chat)
        message = json.loads(raw)["choices"][0]["message"]
        check(status == 200 and "application/json" in content_type and
              message["content"] == "Hi", f"{name} Chat非流式图片", raw[:500])

        status, content_type, raw = request(
            args.base, "/v1/chat/completions", dict(vision_chat, stream=True))
        frames = parse_sse(raw)
        content = "".join(
            frame["choices"][0]["delta"].get("content", "")
            for frame in frames if isinstance(frame, dict) and frame.get("choices"))
        check(status == 200 and "text/event-stream" in content_type and content == "Hi" and
              frames[-1] == "[DONE]", f"{name} Chat流式图片", raw[:800])

        status, content_type, raw = request(args.base, "/v1/responses", vision_response)
        response = json.loads(raw)
        check(status == 200 and "application/json" in content_type and
              response["output"][0]["content"][0]["text"] == "Hi",
              f"{name} Responses非流式图片", raw[:700])

        status, content_type, raw = request(args.base, "/v1/responses",
                                            dict(vision_response, stream=True))
        events = parse_sse(raw)
        deltas = "".join(event.get("delta", "") for event in events
                         if event["type"] == "response.output_text.delta")
        check(status == 200 and "text/event-stream" in content_type and deltas == "Hi" and
              events[-1]["type"] == "response.completed",
              f"{name} Responses流式图片", raw[:1000])

    common = {"prompt": "x", "temperature": 0, "max_tokens": 4, "stop": "Paris"}
    status, _, raw = request(args.base, "/v1/completions", common)
    nonstream = json.loads(raw)["choices"][0]["text"]
    stream_body = dict(common, stream=True)
    status_stream, content_type, raw_stream = request(args.base, "/v1/completions", stream_body)
    frames = parse_sse(raw_stream)
    streamed = "".join(frame["choices"][0]["text"] for frame in frames
                       if isinstance(frame, dict) and frame.get("choices"))
    check(status == status_stream == 200 and "text/event-stream" in content_type and
          nonstream == streamed == " " and frames[-1] == "[DONE]",
          "cross-token-stop-stream-equivalence", raw_stream[:400])

    status, _, raw = request(args.base, "/v1/completions", {
        "prompt": "x", "temperature": 1, "seed": 7, "max_tokens": 2, "logprobs": True,
    })
    choice = json.loads(raw)["choices"][0]
    entries = choice["logprobs"]["content"]
    check(status == 200 and len(entries) == 2 and
          all(isinstance(entry["logprob"], (int, float)) for entry in entries),
          "sampled-logprobs-shape", raw[:500])

    response_body = {
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "instructions": "Be concise.",
        "reasoning": {"effort": "minimal"},
        "temperature": 0,
        "max_output_tokens": 4,
    }
    status, _, raw = request(args.base, "/v1/responses", response_body)
    response = json.loads(raw)
    check(status == 200 and response["status"] == "completed" and
          response["output"][0]["content"][0]["text"] == "Hi",
          "responses-nonstream", raw[:500])

    status, content_type, raw = request(args.base, "/v1/responses",
                                        dict(response_body, stream=True))
    events = parse_sse(raw)
    types = [event["type"] for event in events]
    expected = [
        "response.created", "response.output_item.added", "response.content_part.added",
        "response.output_text.delta", "response.output_text.done",
        "response.content_part.done", "response.output_item.done", "response.completed",
    ]
    deltas = "".join(event.get("delta", "") for event in events
                     if event["type"] == "response.output_text.delta")
    check(status == 200 and "text/event-stream" in content_type and types == expected and
          deltas == "Hi" and [event["sequence_number"] for event in events] == list(range(8)),
          "responses-sse", raw[:1200])

    # A real reasoning prefix becomes a reasoning output item: output[0]
    # non-stream, and reasoning_summary events ahead of the message when
    # streamed. (Seed needs a SAMPLE section, so temperature must be nonzero.)
    reasoning_body = dict(response_body, temperature=1, seed=9101,
                          max_output_tokens=16)
    status, _, raw = request(args.base, "/v1/responses", reasoning_body)
    response = json.loads(raw)
    reasoning_items = [item for item in response["output"] if item["type"] == "reasoning"]
    check(status == 200 and len(reasoning_items) == 1 and
          reasoning_items[0]["summary"] == [
              {"type": "summary_text", "text": "Let me check the weather."}] and
          reasoning_items[0]["content"] == [
              {"type": "reasoning_text", "text": "Let me check the weather."}] and
          response["output"][-1]["content"][0]["text"] == "Hi" and
          response["usage"]["output_tokens_details"]["reasoning_tokens"] > 0,
          "responses-reasoning-nonstream", raw[:800])

    status, content_type, raw = request(args.base, "/v1/responses",
                                        dict(reasoning_body, stream=True))
    events = parse_sse(raw)
    types = [event["type"] for event in events]
    reasoning_deltas = "".join(event.get("delta", "") for event in events
                               if event["type"] == "response.reasoning_summary_text.delta")
    final = events[-1]
    check(status == 200 and "text/event-stream" in content_type and
          types[0] == "response.created" and
          types[1] == "response.output_item.added" and
          events[1]["item"]["type"] == "reasoning" and
          "response.reasoning_summary_part.added" in types and
          "response.reasoning_summary_text.done" in types and
          "response.reasoning_summary_part.done" in types and
          reasoning_deltas == "Let me check the weather." and
          types.index("response.output_item.done") <
          types.index("response.content_part.added") and
          final["type"] == "response.completed" and
          [item["type"] for item in final["response"]["output"]] ==
          ["reasoning", "message"] and
          final["response"]["usage"]["output_tokens_details"]["reasoning_tokens"] > 0 and
          [event["sequence_number"] for event in events] == list(range(len(events))),
          "responses-reasoning-sse", raw[:1500])

    # Engine abort mid-decode: a 503 JSON error non-stream; streamed, the
    # terminal event is response.failed with the error on the response object.
    status, _, raw = request(args.base, "/v1/responses",
                             dict(response_body, temperature=1, seed=5150))
    check(status == 503 and b"aborted" in raw, "responses-failed-503", raw[:300])
    status, _, raw = request(args.base, "/v1/responses",
                             dict(response_body, temperature=1, seed=5150, stream=True))
    events = parse_sse(raw)
    final = events[-1]
    check(status == 200 and final["type"] == "response.failed" and
          final["response"]["status"] == "failed" and
          "aborted" in final["response"]["error"]["message"],
          "responses-failed-stream", raw[:800])

    # A reasoning item replayed from a previous turn attaches to the next
    # assistant message instead of failing the request.
    reasoning_roundtrip = {
        "input": [
            {"type": "reasoning",
             "content": [{"type": "reasoning_text", "text": "thought"}]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "Hi"}]},
            {"role": "user", "content": "again"},
        ],
        "temperature": 0, "max_output_tokens": 4,
    }
    status, _, raw = request(args.base, "/v1/responses", reasoning_roundtrip)
    check(status == 200, "responses-reasoning-roundtrip", raw[:1000])

    tools = [
        {"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}}},
        }},
        {"type": "function", "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {
                "timezone": {"type": "string"}}},
        }},
    ]
    tool_body = {
        "messages": [{"role": "user", "content": "weather"}],
        "tools": tools,
        "temperature": 1,
        "seed": 9001,
        "max_tokens": 80,
    }
    status, _, raw = request(args.base, "/v1/chat/completions", tool_body)
    choice = json.loads(raw)["choices"][0]
    calls = choice["message"].get("tool_calls", [])
    check(status == 200 and calls, "chat-tool-present", raw[:1000])
    call = calls[0]
    call_args = json.loads(call["function"]["arguments"])
    check(status == 200 and choice["finish_reason"] == "tool_calls" and
          call["function"]["name"] == "get_weather" and
          call_args == {"city": "北京", "days": 3},
          "chat-tool-nonstream", raw[:1000])

    status, _, raw = request(args.base, "/v1/chat/completions",
                             dict(tool_body, stream=True))
    frames = parse_sse(raw)
    streamed_name, streamed_args = "", ""
    finish = None
    for frame in frames:
        if not isinstance(frame, dict) or not frame.get("choices"):
            continue
        item = frame["choices"][0]
        finish = item.get("finish_reason") or finish
        for tc in item.get("delta", {}).get("tool_calls", []):
            function = tc.get("function", {})
            streamed_name += function.get("name", "")
            streamed_args += function.get("arguments", "")
    check(finish == "tool_calls" and streamed_name == "get_weather" and
          json.loads(streamed_args) == {"city": "北京", "days": 3},
          "chat-tool-stream", raw[:1600])

    named_body = dict(tool_body, seed=9002,
                      tool_choice={"type": "function", "function": {"name": "get_time"}})
    status, _, raw = request(args.base, "/v1/chat/completions", named_body)
    named_calls = json.loads(raw)["choices"][0]["message"].get("tool_calls", [])
    check(status == 200 and named_calls, "chat-tool-named-present", raw[:1000])
    named_call = named_calls[0]
    check(status == 200 and named_call["function"]["name"] == "get_time" and
          json.loads(named_call["function"]["arguments"])["timezone"] == "Asia/Shanghai",
          "chat-tool-named", raw[:1000])

    required_body = dict(tool_body, seed=9003, tool_choice="required")
    status, _, raw = request(args.base, "/v1/chat/completions", required_body)
    required_calls = json.loads(raw)["choices"][0]["message"].get("tool_calls", [])
    check(status == 200 and required_calls, "chat-tool-required-present", raw[:1000])
    required_call = required_calls[0]
    check(status == 200 and required_call["function"]["name"] == "get_weather" and
          "上海" in json.loads(required_call["function"]["arguments"])["city"],
          "chat-tool-required-multiple", raw[:1000])

    # A complete call of a function the request did not declare goes out as
    # written (vLLM/llama.cpp behavior): the client answers with a tool error
    # and the model can correct itself, instead of the call vanishing.
    status, _, raw = request(args.base, "/v1/chat/completions", dict(tool_body, seed=9004))
    choice = json.loads(raw)["choices"][0]
    undeclared_calls = choice["message"].get("tool_calls", [])
    check(status == 200 and choice["finish_reason"] == "tool_calls" and
          len(undeclared_calls) == 1 and
          undeclared_calls[0]["function"]["name"] == "delete_file" and
          json.loads(undeclared_calls[0]["function"]["arguments"]) == {"path": "/tmp/x"},
          "chat-tool-undeclared-passthrough", raw[:1000])

    response_tools = [
        {"type": "function", "name": "get_weather",
         "parameters": tools[0]["function"]["parameters"]},
        {"type": "function", "name": "get_time",
         "parameters": tools[1]["function"]["parameters"]},
    ]
    response_tool_body = {
        "input": "weather", "tools": response_tools, "temperature": 1,
        "seed": 9001, "max_output_tokens": 80,
    }
    status, _, raw = request(args.base, "/v1/responses", response_tool_body)
    response = json.loads(raw)
    function_calls = [item for item in response["output"] if item["type"] == "function_call"]
    check(status == 200 and function_calls, "responses-tool-present", raw[:1200])
    check(status == 200 and response["status"] == "completed" and
          function_calls[0]["name"] == "get_weather" and
          json.loads(function_calls[0]["arguments"])["days"] == 3,
          "responses-tool-nonstream", raw[:1200])

    status, _, raw = request(args.base, "/v1/responses",
                             dict(response_tool_body, stream=True))
    events = parse_sse(raw)
    event_types = [event["type"] for event in events]
    argument_deltas = "".join(event.get("delta", "") for event in events
                               if event["type"] == "response.function_call_arguments.delta")
    check("response.function_call_arguments.done" in event_types and
          event_types[-1] == "response.completed" and
          json.loads(argument_deltas)["city"] == "北京",
          "responses-tool-stream", raw[:1800])

    roundtrip = {
        "input": [
            {"type": "function_call", "call_id": "call_prev", "name": "get_weather",
             "arguments": "{\"city\":\"北京\"}"},
            {"type": "function_call_output", "call_id": "call_prev", "output": "sunny"},
            {"role": "user", "content": "summarize"},
        ],
        "tools": response_tools, "temperature": 0, "max_output_tokens": 4,
    }
    status, _, raw = request(args.base, "/v1/responses", roundtrip)
    check(status == 200, "responses-tool-roundtrip", raw[:1000])

    # Codex replays freeform (custom) tool history as custom_tool_call items:
    # they normalize into the same assistant/tool message pair instead of 400,
    # and {"type": "custom"} tool definitions are ignored like other built-ins.
    custom_roundtrip = {
        "input": [
            {"type": "custom_tool_call", "call_id": "call_prev", "name": "apply_patch",
             "input": "*** Begin Patch\n*** End Patch\n"},
            {"type": "custom_tool_call_output", "call_id": "call_prev", "output": "patched"},
            {"role": "user", "content": "summarize"},
        ],
        "tools": [{"type": "custom", "name": "apply_patch", "description": "edit files"}],
        "temperature": 0, "max_output_tokens": 4,
    }
    status, _, raw = request(args.base, "/v1/responses", custom_roundtrip)
    check(status == 200, "responses-custom-tool-roundtrip", raw[:1000])

    invalid_history = dict(tool_body)
    invalid_history["messages"] = [{"role": "assistant", "tool_calls": [{
        "id": "bad", "type": "function",
        "function": {"name": "get_weather", "arguments": "not json"},
    }]}]
    status, _, raw = request(args.base, "/v1/chat/completions", invalid_history)
    check(status == 400, "chat-tool-invalid-history", raw[:500])

    status, _, raw = request(args.base, "/v1/completions", {
        "prompt": "x", "temperature": 1, "seed": 424242, "max_tokens": 2,
    })
    check(status == 502, "engine-disconnect-first-request", raw[:300])
    status, _, raw = request(args.base, "/v1/completions", {
        "prompt": "x", "temperature": 0, "max_tokens": 2,
    })
    check(status == 200, "engine-auto-reconnect-next-request", raw[:300])

    status, _, raw = get(args.base, "/health")
    health = json.loads(raw)
    check(status == 200 and health.get("slots") == args.slots,
          "health-slots", raw[:300])
    check(status == 200 and "webp" in health.get("vision", {}).get("formats", []),
          "health声明WebP", raw[:500])

    # the aborted-mid-decode failure (shared KV pool full) is a 503; streamed,
    # an SSE error event after the first token
    status, _, raw = request(args.base, "/v1/completions", {
        "prompt": "x", "temperature": 1, "seed": 5150, "max_tokens": 4,
    })
    check(status == 503 and b"aborted" in raw, "engine-aborted-503", raw[:300])
    status, _, raw = request(args.base, "/v1/completions", {
        "prompt": "x", "temperature": 1, "seed": 5150, "max_tokens": 4, "stream": True,
    })
    check(status == 200 and b"aborted" in raw and b'"error"' in raw,
          "engine-aborted-stream-error", raw[:500])

    # `slots` slow requests run side by side; one more waits for a free slot
    slow_result = []

    def slow_request():
        slow_result.append(request(args.base, "/v1/completions", {
            "prompt": "x", "temperature": 1, "seed": 31337, "max_tokens": 2,
        }))
    slow = [threading.Thread(target=slow_request) for _ in range(args.slots)]
    t0 = time.monotonic()
    for thread in slow:
        thread.start()
    time.sleep(0.25)
    started = time.monotonic()
    status, _, raw = request(args.base, "/v1/completions", {
        "prompt": "x", "temperature": 0, "max_tokens": 2, "stream": True,
    })
    elapsed = time.monotonic() - started
    for thread in slow:
        thread.join()
    slow_wall = time.monotonic() - t0
    events = parse_sse(raw) if status == 200 else []
    empty_wait = any(
        isinstance(event, dict)
        and event.get("choices")
        and event["choices"][0].get("text") == ""
        and event["choices"][0].get("finish_reason") is None
        for event in events
    )
    check(status == 200 and elapsed >= 1.5 and empty_wait,
          "engine-queued-stream-heartbeat", raw[:500])
    check(len(slow_result) == args.slots and all(r[0] == 200 for r in slow_result),
          "engine-queued-owner-completes")
    check(slow_wall < 3.5, "engine-slots-run-concurrently", f"{slow_wall:.1f}s")

    # Anthropic streaming cache-hit reporting: message_start must carry the
    # prefill cache_read_input_tokens from the engine's C line, including after
    # a >1s prefill (keep-alive comment must not emit a premature message_start),
    # with forced tool_choice, and across stop_sequences cancellation (D cancel).
    anthropic_base = {
        "messages": [{"role": "user", "content": "hello cached context"}],
        "enable_thinking": False,
        "temperature": 1,
        "max_tokens": 16,
        "stream": True,
    }
    status, _, raw = request(args.base, "/v1/messages/count_tokens", {
        "messages": anthropic_base["messages"],
        "enable_thinking": False,
    })
    prompt_n = json.loads(raw)["input_tokens"]
    want_cached = max(1, prompt_n - 3) if prompt_n > 3 else max(0, prompt_n - 1)
    check(status == 200 and want_cached > 0, "anthropic-count-tokens", raw[:200])

    # 9201: fast cache hit
    status, _, raw = request(args.base, "/v1/messages", dict(anthropic_base, seed=9201))
    comments, aevents = parse_anthropic_sse(raw)
    starts = [d for n, d in aevents if n == "message_start"]
    deltas = [d for n, d in aevents if n == "message_delta"]
    check(status == 200 and len(starts) == 1 and len(deltas) == 1 and
          starts[0]["message"]["usage"]["cache_read_input_tokens"] == want_cached and
          starts[0]["message"]["usage"]["input_tokens"] == prompt_n - want_cached and
          starts[0]["message"]["usage"]["output_tokens"] == 0 and
          deltas[0]["usage"]["cache_read_input_tokens"] == want_cached and
          deltas[0]["usage"]["input_tokens"] == prompt_n - want_cached and
          deltas[0]["usage"]["output_tokens"] == 1,
          "anthropic-stream-cache-hit-message-start", raw[:1200])

    # 9202: slow prefill (>1s) sends SSE keep-alive comment, then message_start with cache hit
    status, _, raw = request(args.base, "/v1/messages", dict(anthropic_base, seed=9202))
    comments, aevents = parse_anthropic_sse(raw)
    starts = [d for n, d in aevents if n == "message_start"]
    deltas = [d for n, d in aevents if n == "message_delta"]
    check(status == 200 and comments and len(starts) == 1 and len(deltas) == 1 and
          aevents[0][0] == "message_start" and
          starts[0]["message"]["usage"]["cache_read_input_tokens"] == want_cached and
          starts[0]["message"]["usage"]["input_tokens"] == prompt_n - want_cached and
          deltas[0]["usage"]["cache_read_input_tokens"] == want_cached,
          "anthropic-stream-slow-prefill-cache-hit", raw[:1200])

    # 9203: legacy engine omitting C falls back gracefully in message_start, final in message_delta
    status, _, raw = request(args.base, "/v1/messages", dict(anthropic_base, seed=9203))
    _, aevents = parse_anthropic_sse(raw)
    starts = [d for n, d in aevents if n == "message_start"]
    deltas = [d for n, d in aevents if n == "message_delta"]
    check(status == 200 and len(starts) == 1 and len(deltas) == 1 and
          starts[0]["message"]["usage"]["cache_read_input_tokens"] == 0 and
          starts[0]["message"]["usage"]["input_tokens"] == prompt_n and
          deltas[0]["usage"]["cache_read_input_tokens"] == want_cached and
          deltas[0]["usage"]["input_tokens"] == prompt_n - want_cached,
          "anthropic-stream-legacy-engine-fallback", raw[:1200])

    # 9204: stop_sequences cancels via X -> D cancel, preserving cache counts in both events
    status, _, raw = request(args.base, "/v1/messages",
                             dict(anthropic_base, seed=9204, stop_sequences=["is"]))
    _, aevents = parse_anthropic_sse(raw)
    starts = [d for n, d in aevents if n == "message_start"]
    deltas = [d for n, d in aevents if n == "message_delta"]
    check(status == 200 and len(starts) == 1 and len(deltas) == 1 and
          deltas[0]["delta"]["stop_reason"] == "stop_sequence" and
          deltas[0]["delta"]["stop_sequence"] == "is" and
          starts[0]["message"]["usage"]["cache_read_input_tokens"] == want_cached and
          starts[0]["message"]["usage"]["input_tokens"] == prompt_n - want_cached and
          deltas[0]["usage"]["cache_read_input_tokens"] == want_cached and
          deltas[0]["usage"]["input_tokens"] == prompt_n - want_cached,
          "anthropic-stream-stop-sequence-cache-hit", raw[:1200])

    # 9205: forced tool_choice defers parser_prefix until after C arrives
    forced_tool_body = {
        "messages": [{"role": "user", "content": "what time is it?"}],
        "tools": [{"name": "get_time",
                   "input_schema": tools[1]["function"]["parameters"]}],
        "tool_choice": {"type": "tool", "name": "get_time"},
        "temperature": 1,
        "seed": 9205,
        "max_tokens": 80,
        "stream": True,
    }
    status, _, raw = request(args.base, "/v1/messages/count_tokens", {
        "messages": forced_tool_body["messages"],
        "tools": forced_tool_body["tools"],
        "tool_choice": forced_tool_body["tool_choice"],
    })
    tool_prompt_n = json.loads(raw)["input_tokens"]
    tool_want_cached = max(1, tool_prompt_n - 3)
    status, _, raw = request(args.base, "/v1/messages", forced_tool_body)
    _, aevents = parse_anthropic_sse(raw)
    starts = [d for n, d in aevents if n == "message_start"]
    deltas = [d for n, d in aevents if n == "message_delta"]
    check(status == 200 and len(starts) == 1 and len(deltas) == 1 and
          starts[0]["message"]["usage"]["cache_read_input_tokens"] == tool_want_cached and
          starts[0]["message"]["usage"]["input_tokens"] == tool_prompt_n - tool_want_cached and
          deltas[0]["delta"]["stop_reason"] == "tool_use" and
          deltas[0]["usage"]["cache_read_input_tokens"] == tool_want_cached,
          "anthropic-stream-forced-tool-cache-hit", raw[:1400])

    print("RESULT PASS")


if __name__ == "__main__":
    main()
