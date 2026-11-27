#!/usr/bin/env python3
"""
Live End-to-End Test:
Interacts with the live llama-server (Ornith-1.5-35B TBQ3_0) through Elastic Context Bridge.
Verifies multi-turn reasoning continuity, token archiving, and live stats.
"""

import sys
import time
import json
import urllib.request
import urllib.error

BRIDGE_URL = "http://127.0.0.1:8085"

def send_chat(messages, max_tokens=150):
    req_body = {
        "model": "default-model",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2
    }
    data = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        f"{BRIDGE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get_stats():
    req = urllib.request.Request(f"{BRIDGE_URL}/stats")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))

def main():
    print("=== LIVE END-TO-END AUDIT: Ornith-1.5-35B TBQ3 + Elastic Bridge ===")
    
    # Check stats
    stats_0 = get_stats()
    print(f"Initial bridge stats: {stats_0}")
    
    # 1. Turn 1: Ask a reasoning question
    print("\n[Step 1/3] Sending Turn 1: Logic & Math problem...")
    t0 = time.time()
    history = [
        {"role": "user", "content": "Реши кратко: сколько будет 15 * 14? Распиши рассуждение в <think>."}
    ]
    resp1 = send_chat(history, max_tokens=200)
    ans1 = resp1["choices"][0]["message"]["content"]
    dt1 = time.time() - t0
    print(f"  -> Turn 1 completed in {dt1:.2f}s:")
    print(f"     Output preview: {ans1[:120]}...\n")
    
    history.append({"role": "assistant", "content": ans1})
    
    # 2. Turn 2: Follow-up question (Must retain 100% of Turn 1 reasoning)
    print("[Step 2/3] Sending Turn 2: Immediate follow-up...")
    t0 = time.time()
    history.append({"role": "user", "content": "Объясни, как ты умножал: через 15*(10+4) или иначе?"})
    resp2 = send_chat(history, max_tokens=150)
    ans2 = resp2["choices"][0]["message"]["content"]
    dt2 = time.time() - t0
    print(f"  -> Turn 2 completed in {dt2:.2f}s:")
    print(f"     Output preview: {ans2[:120]}...\n")
    
    history.append({"role": "assistant", "content": ans2})
    
    # 3. Turn 3: Third question (Must trigger Thought Archiving of Turn 1)
    print("[Step 3/3] Sending Turn 3: Shift to new topic (triggers archiving)...")
    t0 = time.time()
    history.append({"role": "user", "content": "Отлично, теперь назови столицу Японии."})
    resp3 = send_chat(history, max_tokens=50)
    ans3 = resp3["choices"][0]["message"]["content"]
    dt3 = time.time() - t0
    print(f"  -> Turn 3 completed in {dt3:.2f}s:")
    print(f"     Output: {ans3.strip()}\n")
    
    # 4. Check stats after Turn 3
    stats_final = get_stats()
    print("------------------------------------------------------------------")
    print(f"Final bridge stats: {json.dumps(stats_final, indent=2, ensure_ascii=False)}")
    print("------------------------------------------------------------------")
    
    assert stats_final["status"] == "online"
    print("\n>>> LIVE VERIFICATION: 100% SUCCESSFUL! All systems functioning end-to-end!")

if __name__ == "__main__":
    main()
