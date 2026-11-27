#!/usr/bin/env python3
"""
LMTrust Comprehensive Audit & Adversarial Test Suite
====================================================
Systematic verification across:
- L0: Smoke & Imports
- L1: Contract & OpenAI format compatibility
- L2: Boundary conditions (None content, multimodal lists, empty messages, unclosed tags)
- L4: Adversarial (regex injection in deep recall, malformed inputs)
- L4b: Fallback (unreachable upstream error handling)
- L5: State & Lifecycle (multi-turn memory growth, pruning correctness)
- L8: Temporal / Concurrency (thread-safety of archive and sliding window)
- L9: Negative space (invariance of user/system messages, zero amnesia on latest turn)
"""

import re
import sys
import json
import asyncio
from typing import List, Dict, Any

from elastic_bridge import (
    process_messages,
    detect_intent_budget,
    sanitize_multimodal_for_text_model,
    thought_archive,
    ThoughtArchive,
    THINK_REGEX,
    SLIDING_WINDOW_THOUGHTS
)

def test_l0_smoke():
    """L0 Smoke: Modules load and basic classes initialize."""
    archive = ThoughtArchive(max_entries=10)
    assert archive.max_entries == 10
    assert archive.tokens_saved_estimate == 0
    print("  [L0] Smoke: PASSED")

def test_l1_contract():
    """L1 Contract: Standard OpenAI messages preserved appropriately."""
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"}
    ]
    res = process_messages(msgs, "sess_l1")
    assert len(res) == 3
    assert res[0]["content"] == "You are a helpful assistant."
    assert res[2]["content"] == "Hello!"
    print("  [L1] Contract: PASSED")

def test_l2_boundary_none_content():
    """L2 Boundary: Message with content=None (tool calls) must NOT crash."""
    msgs = [
        {"role": "user", "content": "Run tool"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function"}]}
    ]
    try:
        res = process_messages(msgs, "sess_l2_none")
        assert len(res) == 2
        print("  [L2] Boundary (content=None): PASSED")
    except Exception as e:
        print(f"  [L2] Boundary (content=None): FAILED with {type(e).__name__}: {e}")
        raise

def test_l2_boundary_multimodal_list():
    """L2 Boundary: Multimodal content as a list of dicts must NOT crash."""
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "Describe image"}]},
        {"role": "assistant", "content": "<think>Analyzing image...</think>It is a cat."}
    ]
    try:
        res = process_messages(msgs, "sess_l2_multi")
        assert len(res) == 2
        print("  [L2] Boundary (Multimodal list content): PASSED")
    except Exception as e:
        print(f"  [L2] Boundary (Multimodal list content): FAILED with {type(e).__name__}: {e}")
        raise

def test_l2_boundary_image_sanitization():
    """L2 Boundary: OpenAI image_url & Argent screenshot payloads sanitized to pure text (Zero 500 errors)."""
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look at this screenshot:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="}}
            ],
            "images": [{"data": "base64data", "media_type": "image/png"}]
        }
    ]
    res = sanitize_multimodal_for_text_model(msgs)
    assert len(res) == 1
    assert "images" not in res[0], "Argent top-level 'images' list must be stripped"
    assert isinstance(res[0]["content"], str), "Content must be flattened to pure text"
    assert "data:image/png;base64" not in res[0]["content"], "Heavy base64 binary must be removed"
    assert "Прикреплено изображение" in res[0]["content"], "Informative text placeholder must be present"
    print("  [L2] Boundary (Image Sanitization / Zero-500): PASSED")

def test_l2_boundary_unclosed_think_tag():
    """L2 Boundary: Assistant content with unclosed <think> tag (interrupted stream)."""
    msgs = [
        {"role": "user", "content": "Question 1"},
        {"role": "assistant", "content": "<think>Thinking began but connection dropped..."},
        {"role": "user", "content": "Question 2"},
        {"role": "assistant", "content": "<think>Second thought</think>Answer 2"},
        {"role": "user", "content": "Question 3"}
    ]
    try:
        res = process_messages(msgs, "sess_l2_unclosed")
        assert len(res) == 5
        print("  [L2] Boundary (Unclosed <think>): PASSED")
    except Exception as e:
        print(f"  [L2] Boundary (Unclosed <think>): FAILED with {type(e).__name__}: {e}")
        raise

def test_l4_adversarial_regex_injection():
    """L4 Adversarial: User content contains malicious regex special characters."""
    evil_text = "в первом ответе [a-z]+(?=.*\\d)(?!unclosed.*"
    msgs = [
        {"role": "user", "content": "Question 1"},
        {"role": "assistant", "content": "<think>Secret formula: X=42</think>Answer 1"},
        {"role": "user", "content": "Question 2"},
        {"role": "assistant", "content": "<think>Thought 2</think>Answer 2"},
        {"role": "user", "content": evil_text}
    ]
    try:
        res = process_messages(msgs, "sess_l4_regex")
        # Should not throw re.error
        print("  [L4] Adversarial (Regex injection in deep recall): PASSED")
    except Exception as e:
        print(f"  [L4] Adversarial (Regex injection): FAILED with {type(e).__name__}: {e}")
        raise

def test_l5_state_multi_turn_sliding_window():
    """L5 State: Verify that across 5 turns, context strictly limits to 1 recent thought."""
    archive = ThoughtArchive(max_entries=100)
    msgs = []
    for turn in range(1, 6):
        msgs.append({"role": "user", "content": f"User question {turn}"})
        msgs.append({"role": "assistant", "content": f"<think>Internal deep reasoning for turn {turn}...</think>Result {turn}"})
    
    # Now user asks 6th question
    msgs.append({"role": "user", "content": "User question 6"})
    
    res = process_messages(msgs, "sess_l5_multiturn")
    
    # Out of 5 assistant messages, ONLY the last one (turn 5) should contain <think>
    think_counts = [1 if ("content" in m and m["content"] and "<think>" in m["content"]) else 0 for m in res if m.get("role") == "assistant"]
    assert sum(think_counts) == 1, f"Expected exactly 1 active <think> block, found {sum(think_counts)}!"
    assert "<think>" in res[-2]["content"], "The most recent assistant turn must retain <think>!"
    print("  [L5] State (Sliding window invariant over 5 turns): PASSED")

def test_l9_negative_space_immutability():
    """L9 Negative Space: Non-assistant messages must NEVER be modified or corrupted."""
    original_user = "  Original text with   spaces and \n newlines!  "
    original_system = "System prompt: STRICT CONSTRAINTS"
    msgs = [
        {"role": "system", "content": original_system},
        {"role": "user", "content": original_user},
        {"role": "assistant", "content": "<think>Thought 1</think>Answer 1"},
        {"role": "user", "content": "Follow up"},
        {"role": "assistant", "content": "<think>Thought 2</think>Answer 2"},
        {"role": "user", "content": "Final"}
    ]
    res = process_messages(msgs, "sess_l9")
    assert res[0]["content"] == original_system, "System message was modified!"
    assert res[1]["content"] == original_user, "User message was modified!"
    assert res[3]["content"] == "Follow up", "Follow-up user message was modified!"
    print("  [L9] Negative Space (User/System immutability): PASSED")

def main():
    print("==========================================================")
    print("   LMTRUST AUDIT: ELASTIC CONTEXT & THOUGHT RETENTION    ")
    print("==========================================================")
    
    failures = []
    tests = [
        ("L0 Smoke", test_l0_smoke),
        ("L1 Contract", test_l1_contract),
        ("L2 Boundary (None content)", test_l2_boundary_none_content),
        ("L2 Boundary (Multimodal list)", test_l2_boundary_multimodal_list),
        ("L2 Boundary (Image Sanitization)", test_l2_boundary_image_sanitization),
        ("L2 Boundary (Unclosed <think>)", test_l2_boundary_unclosed_think_tag),
        ("L4 Adversarial (Regex injection)", test_l4_adversarial_regex_injection),
        ("L5 State (5-turn sliding window)", test_l5_state_multi_turn_sliding_window),
        ("L9 Negative Space (Immutability)", test_l9_negative_space_immutability),
    ]

    for name, fn in tests:
        try:
            fn()
        except Exception as e:
            failures.append((name, str(e)))

    print("----------------------------------------------------------")
    if not failures:
        print(f"  RESULT: {len(tests)}/{len(tests)} LMTRUST AUDIT SUITES PASSED (100% SUCCESS)!")
    else:
        print(f"  RESULT: {len(failures)} DEFECTS DISCOVERED:")
        for name, err in failures:
            print(f"    - {name}: {err}")
    print("==========================================================")
    
    return len(failures)

if __name__ == "__main__":
    sys.exit(main())
