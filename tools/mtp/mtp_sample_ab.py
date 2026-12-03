"""Exercise pure MTP sampling on a running test server. Compare per-request digests across runs."""
import argparse
import concurrent.futures
import hashlib
import json
import threading
import time
import urllib.request

PROMPTS = (
    'Write a Python function for merge sort, then explain its invariants.',
    'Explain why the square root of two is irrational, step by step.',
    'Give a small SQL example using a window function and describe its output.',
    'Explain why tides occur and how the moon and sun affect them.',
)


def batch(url, count, tokens, top_k, temperature, tag):
    barrier = threading.Barrier(count)

    def request(i):
        payload = dict(model='qwen', messages=[dict(role='user', content=f"Case {tag}-{i}. {PROMPTS[i]}")],
                       max_tokens=tokens, temperature=temperature, top_k=top_k, top_p=0.9,
                       min_p=0.06, presence_penalty=0.2, repeat_penalty=1.03, seed=710 + i)
        if tag == 'early-exit' and i == 0:
            payload.update(enable_thinking=False, max_tokens=48,
                           messages=[dict(role='user', content='Reply with the single word OK.')])
        req = urllib.request.Request(url, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
        barrier.wait(timeout=30)
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.load(response)
        choice = result['choices'][0]
        digest = hashlib.sha256(json.dumps(choice['message'], sort_keys=True).encode()).hexdigest()
        return [result['usage']['completion_tokens'], choice['finish_reason'], digest]

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        rows = list(pool.map(request, range(count)))
    seconds = time.perf_counter() - start
    return dict(case=tag, concurrency=count, seconds=round(seconds, 3),
                tokens_per_sec=round(sum(row[0] for row in rows) / seconds, 2), outputs=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18731/v1/chat/completions')
    parser.add_argument('--reference', help='JSONL from the same cases/configuration on the reference engine')
    args = parser.parse_args()
    reference = {}
    if args.reference:
        with open(args.reference, encoding='utf8') as stream:
            reference = {row['case']: row['outputs'] for row in map(json.loads, stream)}
    failed = []
    for case in [(1, 32, 40, 0.65, 'warm'), (1, 128, 40, 0.65, 'solo'),
                 (2, 128, 40, 0.65, 'pair'), (4, 128, 40, 0.65, 'four'),
                 (2, 64, 0, 0.65, 'dense'), (1, 64, 40, 0, 'greedy'),
                 (2, 128, 40, 0.65, 'early-exit')]:
        row = batch(args.url, *case)
        print(json.dumps(row), flush=True)
        if args.reference and reference.get(row['case']) != row['outputs']:
            failed.append(row['case'])
    if failed:
        raise SystemExit('Output mismatch: ' + ', '.join(failed))
