"""Concurrent-slots throughput probe: N simultaneous greedy completions."""
import argparse
import json
import threading
import time
import urllib.request

PROMPTS = [
    "Напиши на Python класс LRU-кэша с тестами и подробными комментариями.",
    "Write a detailed explanation of how B-tree indexes work in databases.",
    "Объясни пошагово, как работает алгоритм Дейкстры, с примером.",
    "Write a Rust function that parses a CSV line, with unit tests.",
]


def one(port: int, prompt: str, n_predict: int, out: list, idx: int):
    body = json.dumps({"prompt": prompt, "n_predict": n_predict,
                       "temperature": 0, "seed": 1}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        data = json.loads(r.read())
    out[idx] = (data["timings"]["predicted_per_second"],
                data["timings"]["predicted_n"], time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    results: list = [None] * args.slots
    threads = [
        threading.Thread(target=one, args=(args.port, PROMPTS[i % len(PROMPTS)],
                                           args.n, results, i))
        for i in range(args.slots)
    ]
    wall0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - wall0

    total_tokens = sum(r[1] for r in results)
    for i, (tps, n, dt) in enumerate(results):
        print(f"slot {i}: {tps:.2f} t/s per-stream, {n} tokens in {dt:.1f}s")
    print(f"aggregate: {total_tokens} tokens in {wall:.1f}s wall = "
          f"{total_tokens / wall:.2f} t/s total")


if __name__ == "__main__":
    main()
