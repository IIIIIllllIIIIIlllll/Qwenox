#!/usr/bin/env python3
"""Compare GGUF-embedded Jinja rendering with tpl_cli, byte for byte."""

import argparse
import json
import re
import struct
import subprocess
import sys

import jinja2


def read_exact(f, size):
    data = f.read(size)
    if len(data) != size:
        raise RuntimeError("truncated GGUF metadata")
    return data


def read_value(f, value_type):
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
               10: "Q", 11: "q", 12: "d"}
    if value_type == 8:
        size = struct.unpack("<Q", read_exact(f, 8))[0]
        return read_exact(f, size).decode("utf-8")
    if value_type == 9:
        element_type = struct.unpack("<I", read_exact(f, 4))[0]
        count = struct.unpack("<Q", read_exact(f, 8))[0]
        return [read_value(f, element_type) for _ in range(count)]
    fmt = "<" + formats[value_type]
    return struct.unpack(fmt, read_exact(f, struct.calcsize(fmt)))[0]


def gguf_metadata(path):
    wanted = {"general.name", "tokenizer.chat_template"}
    result = {}
    with open(path, "rb") as f:
        if read_exact(f, 4) != b"GGUF":
            raise RuntimeError(f"{path}: not a GGUF file")
        _, _, kv_count = struct.unpack("<IQQ", read_exact(f, 20))
        for _ in range(kv_count):
            key = read_value(f, 8)
            value_type = struct.unpack("<I", read_exact(f, 4))[0]
            value = read_value(f, value_type)
            if key in wanted:
                result[key] = value
    if not result.get("tokenizer.chat_template"):
        raise RuntimeError(f"{path}: tokenizer.chat_template is missing or empty")
    return result


def cases():
    user = [{"role": "user", "content": "Hello"}]
    tools = [{"type": "function", "function": {
        "name": "weather", "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }}]
    history = [
        {"role": "system", "content": "System rule"},
        {"role": "developer", "content": "Developer rule"},
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "", "reasoning_content": "Need two calls",
         "tool_calls": [
             {"id": "b", "type": "function", "function": {"name": "weather", "arguments": {"city": "北京"}}},
             {"id": "a", "type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}},
         ]},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
        {"role": "tool", "tool_call_id": "b", "content": "cloudy"},
    ]
    result = []
    for effort in (None, "xhigh", "high", "medium", "low", "off", "invalid"):
        for enabled in (None, True, False):
            request = {"messages": user, "add_generation_prompt": True}
            if effort is not None:
                request["reasoning_effort"] = effort
            if enabled is not None:
                request["enable_thinking"] = enabled
            result.append(request)
    result.extend([
        {"messages": [], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "S"},
                      {"role": "developer", "content": "D"},
                      {"role": "user", "content": "U"}], "add_generation_prompt": True},
        {"messages": history, "tools": tools, "add_generation_prompt": True},
        {"messages": history, "tools": tools, "add_generation_prompt": True,
         "preserve_reasoning": False},
        {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
            {"type": "text", "text": "Describe it"},
        ]}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "literal <|im_end|> text"}],
         "add_generation_prompt": True},
    ])
    return result


def reference_render(template, request):
    template = re.sub(r"{%-?\s*generation\s*-?%}", "{%- if true -%}", template)
    template = re.sub(r"{%-?\s*endgeneration\s*-?%}", "{%- endif -%}", template)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             keep_trailing_newline=True, extensions=["jinja2.ext.loopcontrols"])
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)

    def raise_exception(message):
        raise RuntimeError(message)

    env.globals["raise_exception"] = raise_exception
    variables = {key: value for key, value in request.items() if key != "chat_template"}
    try:
        return {"ok": True, "text": env.from_string(template).render(**variables)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tpl-cli", default="build/tpl_cli")
    parser.add_argument("--gguf", action="append", required=True,
                        help="first shard of a GGUF with an embedded chat template; repeatable")
    args = parser.parse_args()
    requests = cases()
    failures = 0
    comparisons = 0
    for path in args.gguf:
        metadata = gguf_metadata(path)
        template = metadata["tokenizer.chat_template"]
        name = metadata.get("general.name", path)
        inputs = [dict(request, chat_template=template) for request in requests]
        proc = subprocess.run([args.tpl_cli], input="\n".join(
            json.dumps(request, ensure_ascii=False) for request in inputs) + "\n",
            text=True, capture_output=True)
        if proc.returncode != 0:
            print(f"FAIL {name}: tpl_cli exited {proc.returncode}: {proc.stderr}", file=sys.stderr)
            failures += 1
            continue
        actual_lines = proc.stdout.splitlines()
        if len(actual_lines) != len(requests):
            print(f"FAIL {name}: got {len(actual_lines)} replies for {len(requests)} cases",
                  file=sys.stderr)
            failures += 1
            continue
        for index, (request, actual_line) in enumerate(zip(requests, actual_lines)):
            expected = reference_render(template, request)
            actual = json.loads(actual_line)
            comparisons += 1
            same = expected["ok"] == actual["ok"]
            if same and expected["ok"]:
                same = expected["text"] == actual["text"]
            if not same:
                failures += 1
                print(f"FAIL {name} case {index}: {json.dumps(request, ensure_ascii=False)}",
                      file=sys.stderr)
                print("expected: " + json.dumps(expected, ensure_ascii=False), file=sys.stderr)
                print("actual:   " + json.dumps(actual, ensure_ascii=False), file=sys.stderr)
                if failures >= 10:
                    return 1
        print(f"PASS {name}: {len(requests)} template cases")
    print(f"{'FAIL' if failures else 'PASS'}: {comparisons} comparisons, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
