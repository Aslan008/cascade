"""Comprehensive unit and API integration tests for configs/elastic_bridge.py."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
if str(CONFIGS_DIR) not in sys.path:
    sys.path.insert(0, str(CONFIGS_DIR))

import elastic_bridge as eb  # noqa: E402


def test_estimate_tokens_empty_and_nonempty():
    assert eb.estimate_tokens("") == 0
    assert eb.estimate_tokens("hi") == 1
    assert eb.estimate_tokens("a" * 350) == 100


def test_compute_session_key_is_deterministic():
    k1 = eb.compute_session_key("hello world")
    k2 = eb.compute_session_key("hello world")
    k3 = eb.compute_session_key("different prompt")
    assert k1 == k2 and len(k1) == 24
    assert k1 != k3


def test_thought_archive_lru_and_turn_eviction():
    arch = eb.ThoughtArchive(max_entries=2, max_turns_per_session=2)
    arch.store_thought("s1", 1, "t1")
    arch.store_thought("s2", 1, "t2")
    arch.store_thought("s3", 1, "t3")  # evicts s1
    assert arch.get_thought("s1", 1) is None
    assert arch.get_thought("s2", 1) == "t2"
    arch.store_thought("s3", 2, "t3b")
    arch.store_thought("s3", 3, "t3c")  # evicts turn 1 of s3
    assert arch.get_thought("s3", 1) is None
    assert arch.get_latest_thought("s3") == "t3c"


def test_enforce_context_safeguard_small_ctx_and_orphan_tools():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "call", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "result " * 200},
        {"role": "user", "content": "final question"},
    ]
    res = eb.enforce_context_safeguard(msgs, max_tokens=512, max_ctx=1024)
    assert res[0]["role"] == "system"
    # Leading non-system message must not be an orphaned tool message
    assert res[1]["role"] != "tool"


def test_process_messages_deep_recall_no_duplicate_think():
    arch_key = "test_no_dup_recall"
    msgs = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "<think>old thought</think>ans1", "reasoning_content": "old thought"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "ans2", "reasoning_content": "fresh"},
        {"role": "user", "content": "что ты думал в первом ответе в черновике?"},
    ]
    out = eb.process_messages(msgs, arch_key)
    assert out[1]["content"].count("<think>") == 1


def test_identical_tool_loop_detection():
    msgs = [
        {"role": "user", "content": "do task"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": '{"p":"a"}'}}]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": '{"p":"a"}'}}]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": '{"p":"a"}'}}]},
    ]
    hit = eb._detect_identical_tool_loop(msgs, threshold=3)
    assert hit == ("read", 3)


def test_bridge_health_stats_and_upstream_down_502():
    orig_target = eb.TARGET_URL
    eb.TARGET_URL = "http://127.0.0.1:19998"  # closed port
    try:
        with TestClient(eb.app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"
            assert h.json()["upstream_ok"] is False

            st = client.get("/stats")
            assert st.status_code == 200
            assert "metrics" in st.json()

            models = client.get("/v1/models")
            assert models.status_code == 200
            ids = [m["id"] for m in models.json()["data"]]
            assert "bonsai-2.5" in ids

            resp = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            })
            assert resp.status_code == 502
            assert "upstream_unavailable" in resp.json()["error"]["type"]
    finally:
        eb.TARGET_URL = orig_target


def test_symbolic_step_skipping_disabled_by_default():
    assert eb.SYMBOLIC_STEP_SKIPPING is False


def test_should_inject_symbolic_tools_triggers():
    assert eb.should_inject_symbolic_tools("Реши логическую задачу: кто в каком доме живёт?")
    assert eb.should_inject_symbolic_tools("Составь топологический порядок шагов с зависимостями")
    assert eb.should_inject_symbolic_tools("Solve this scheduling assignment with constraints")
    assert not eb.should_inject_symbolic_tools("Привет, как дела?")
    assert not eb.should_inject_symbolic_tools("Write a Python binary search function")


def test_execute_symbolic_tool_constraints_and_plan():
    if eb.symbolic_assistant is None or not eb.symbolic_assistant.bridge.is_available:
        return
    res = eb.execute_symbolic_tool("solve_constraints", {
        "items": ["Анна", "Борис", "Виктор"],
        "slots": ["1", "2", "3"],
        "constraints": ["Анна != 1", "Борис == 2", "Виктор != 3"],
    })
    assert res is not None and res["status"] == "SAT"
    assert res["solution"]["борис"] == "2"

    plan_res = eb.execute_symbolic_tool("solve_plan", {
        "steps": ["A", "B", "C"],
        "constraints": ["B требует A", "C после B"],
    })
    assert plan_res is not None and plan_res["status"] == "SAT"

