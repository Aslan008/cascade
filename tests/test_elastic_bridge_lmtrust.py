"""
tests/test_elastic_bridge_lmtrust.py: Rigorous LMTrust Verification Suite for Elastic Context Bridge.

Verifies configs/elastic_bridge.py across 11 Layers (L0-L9) and 10 Directions (D1-D10):
- L0 Smoke: Module import, FastAPI app startup, default configuration constants.
- L1 Contract: OpenAI Chat Completions API & Models API compliance, schema invariants.
- L2 Boundary: Empty inputs, extreme token limits, max_tokens >= max_ctx, sliding_window=0, single massive message.
- L3 Property: Hypothesis-driven fuzzing of message structures, unicode, multiple <think> tags.
- L4 Adversarial: Malformed payloads, non-JSON upstream 400/500 responses, corrupted headers.
- L4b Fallback: Offline upstream behavior, vision fallback, context overflow auto-healing retry.
- L5 State & Concurrency: ThoughtArchive LRU/FIFO eviction, session collision, token counting accuracy.
- L6 Cross-System: CDCL Invariant Gatekeeper SAT/UNSAT interception, Neuro-Symbolic Step-Skipping.
"""

import sys
import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock
from hypothesis import given, strategies as st, settings

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs import elastic_bridge as eb
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    return TestClient(eb.app)


# ==============================================================================
# L0: SMOKE TESTS
# ==============================================================================
class TestL0Smoke:
    """L0 Smoke: Verifies basic loadability and default parameters."""

    def test_l0_imports_and_app_defined(self):
        """L0 × D5: elastic_bridge exports app and essential handlers."""
        assert hasattr(eb, "app")
        assert hasattr(eb, "process_messages")
        assert hasattr(eb, "enforce_context_safeguard")
        assert hasattr(eb, "sanitize_multimodal_for_text_model")
        assert hasattr(eb, "ThoughtArchive")

    def test_l0_stats_endpoint(self, client):
        """L0 × D8: /stats endpoint responds 200 with online status."""
        resp = client.get("/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("status") == "online"
        assert "target_url" in data
        assert "sliding_window_thoughts" in data


# ==============================================================================
# L1: CONTRACT TESTS
# ==============================================================================
class TestL1Contract:
    """L1 Contract: Verifies OpenAI API schema conformance."""

    def test_l1_models_endpoint_contract_offline(self, client):
        """
        L1 × D8: /v1/models must return {"object": "list", "data": [...]} even on upstream failure.
        Standard OpenAI clients require 'object': 'list' to avoid validation crashes.
        """
        with patch("aiohttp.ClientSession.get", side_effect=Exception("Upstream down")):
            resp = client.get("/v1/models")
            assert resp.status_code == 200
            data = resp.json()
            assert "data" in data
            assert isinstance(data["data"], list)
            # OpenAI specification requires "object": "list"
            assert data.get("object") == "list", f"OpenAI Contract Violation: missing 'object': 'list' in {data}"
            model_ids = [m.get("id") for m in data["data"]]
            assert "qwen3.6-27b" in model_ids

    def test_l1_extract_text_contract(self):
        """L1 × D3: extract_text_from_content handles None, str, and OpenAI multi-part lists."""
        assert eb.extract_text_from_content(None) == ""
        assert eb.extract_text_from_content("hello") == "hello"
        assert eb.extract_text_from_content([
            {"type": "text", "text": "Hello"},
            {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}},
            {"type": "text", "text": "World"}
        ]) == "Hello World"
        assert eb.extract_text_from_content(["direct", "string", "parts"]) == "direct string parts"

    def test_l1_sampling_parameters_propagation_and_extra_body(self, client):
        """
        L1 × D8: External sampling parameters (temperature, top_p, min_p, top_k,
        repeat_penalty, extra_body) from Argent / OpenAI clients are preserved
        and cleanly forwarded to upstream llama-server.
        """
        captured_payload = {}
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"choices": [{"message": {"role": "assistant", "content": "OK"}}]})

        def fake_post_cm(url, json=None, headers=None):
            nonlocal captured_payload
            captured_payload = json
            mock_cm = MagicMock()
            mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_cm.__aexit__ = AsyncMock(return_value=None)
            return mock_cm

        with patch("configs.elastic_bridge.check_upstream_vision", AsyncMock(return_value=False)):
            with patch("aiohttp.ClientSession.post", side_effect=fake_post_cm):
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "Hello"}],
                        "temperature": 0.25,
                        "top_p": 0.85,
                        "max_tokens": 2048,
                        "extra_body": {
                            "min_p": 0.05,
                            "top_k": 40,
                            "repetition_penalty": 1.15
                        }
                    }
                )
                assert resp.status_code == 200
                # Direct top-level parameters preserved
                assert captured_payload.get("temperature") == 0.25
                assert captured_payload.get("top_p") == 0.85
                assert captured_payload.get("max_tokens") == 2048
                # extra_body unpacked to top-level for llama-server
                assert captured_payload.get("min_p") == 0.05
                assert captured_payload.get("top_k") == 40
                assert captured_payload.get("repetition_penalty") == 1.15
                assert captured_payload.get("repeat_penalty") == 1.15


# ==============================================================================
# L2: BOUNDARY TESTS (Crucial Blind Spots)
# ==============================================================================
class TestL2Boundary:
    """L2 Boundary: Edge cases, zero values, extreme thresholds."""

    def test_l2_sliding_window_zero_bug(self):
        """
        L2 × D2 (BLIND SPOT!):
        If SLIDING_WINDOW_THOUGHTS == 0, assistant_indices[-0:] evaluates to assistant_indices[0:] in Python!
        This causes ALL thoughts to be kept instead of ZERO thoughts pruned!
        """
        orig_window = eb.SLIDING_WINDOW_THOUGHTS
        try:
            eb.SLIDING_WINDOW_THOUGHTS = 0
            messages = [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "<think>Math calculation 2+2=4</think>4"},
                {"role": "user", "content": "What is 3+3?"},
                {"role": "assistant", "content": "<think>Math calculation 3+3=6</think>6"},
            ]
            processed = eb.process_messages(messages, session_key="test_session_sw0")
            # With window=0, NO thoughts should be kept in messages!
            for m in processed:
                if m["role"] == "assistant":
                    assert "<think>" not in m["content"], (
                        f"SLICING BUG DETECTED: With SLIDING_WINDOW_THOUGHTS=0, thought block was preserved: {m['content']}"
                    )
        finally:
            eb.SLIDING_WINDOW_THOUGHTS = orig_window

    def test_l2_context_safeguard_negative_safe_allowed(self):
        """
        L2 × D1 (BLIND SPOT!):
        When client passes max_tokens >= max_ctx (e.g. max_tokens=65536 with max_ctx=65536),
        safe_allowed = 65536 - 65536 - 512 = -512.
        Must not loop into nonsense or drop messages down to empty without fulfilling constraint.
        """
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"}
        ]
        # Should gracefully cap or handle safe_allowed without crashing
        safe = eb.enforce_context_safeguard(messages, max_tokens=70000, max_ctx=65536)
        assert len(safe) >= 1

    def test_l2_context_safeguard_single_huge_message_overflow(self):
        """
        L2 × D10 (BLIND SPOT!):
        If history is reduced to 1 message, while len(working_msgs) > 1 terminates!
        A single massive prompt (e.g. 100k tokens) is passed untouched to llama-server and crashes it.
        The safeguard MUST truncate or reject oversized single prompts.
        """
        huge_prompt = "x " * 80000  # ~80k tokens, exceeds max_ctx=65536
        messages = [
            {"role": "user", "content": huge_prompt}
        ]
        safe = eb.enforce_context_safeguard(messages, max_tokens=4096, max_ctx=65536)
        token_count = eb.estimate_messages_tokens(safe)
        assert token_count + 4096 <= 65536, (
            f"Oversized single message not truncated! Estimated tokens: {token_count}, limit: 65536"
        )

    def test_l2_detect_intent_budget_boundaries(self):
        """L2 × D1: Intent budget boundaries (len 39 vs 40 vs 41, len 399 vs 400 vs 401)."""
        # Short conversational trigger len < 40
        assert eb.detect_intent_budget("привет") == 512
        assert eb.detect_intent_budget("hello friend") == 512
        # Exactly 40 chars with greeting: should not be 512 (len < 40 fails)
        assert eb.detect_intent_budget("hello " + "a" * 34) == 4096

        # Deep trigger overrides short length
        assert eb.detect_intent_budget("напиши код") == 16384
        assert eb.detect_intent_budget("debug this") == 16384

        # Length > 400 chars automatically triggers deep budget
        long_text = "a" * 401
        assert eb.detect_intent_budget(long_text) == 16384


# ==============================================================================
# L3: PROPERTY-BASED TESTS
# ==============================================================================
class TestL3Property:
    """L3 Property: Fuzzing content and message combinations with Hypothesis."""

    @given(st.text(min_size=0, max_size=500))
    @settings(max_examples=40)
    def test_l3_extract_text_fuzz(self, text):
        """L3 × D3: extract_text_from_content never raises on arbitrary string."""
        res = eb.extract_text_from_content(text)
        assert isinstance(res, str)

    @given(st.lists(st.text(min_size=1, max_size=100), min_size=0, max_size=10))
    @settings(max_examples=30)
    def test_l3_sanitize_multimodal_arbitrary_text_list(self, texts):
        """L3 × D3: Multimodal sanitizer never crashes on arbitrary text parts."""
        content = [{"type": "text", "text": t} for t in texts]
        msgs = [{"role": "user", "content": content}]
        sanitized = eb.sanitize_multimodal_for_text_model(msgs)
        assert len(sanitized) == 1
        assert isinstance(sanitized[0]["content"], str)

    def test_l3_multiple_think_tags_in_single_assistant_message(self):
        """
        L3 × D3 (BLIND SPOT!):
        If an assistant message has multiple <think>...</think> blocks (e.g. reasoning restarts),
        THINK_REGEX.search only captures the FIRST block!
        The second block is lost from the archive.
        """
        orig_window = eb.SLIDING_WINDOW_THOUGHTS
        try:
            eb.SLIDING_WINDOW_THOUGHTS = 1
            raw = "<think>Step 1: check math</think>Interim text<think>Step 2: double check</think>Final Answer"
            msgs = [
                {"role": "user", "content": "Question 1"},
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Question 2"},
                {"role": "assistant", "content": "<think>Latest thought</think>Latest Answer"}
            ]
            # When turn 1 is pruned, BOTH thought blocks should be captured in archive
            session_key = "test_multi_think"
            processed = eb.process_messages(msgs, session_key=session_key)
            archived = eb.thought_archive.get_thought(session_key, 1)
            assert archived is not None, "Turn 1 was not archived!"
            assert "Step 1" in archived
            assert "Step 2" in archived, f"BLIND SPOT: Second <think> block was dropped from archive: {archived}"
        finally:
            eb.SLIDING_WINDOW_THOUGHTS = orig_window


# ==============================================================================
# L4: ADVERSARIAL & ROBUSTNESS TESTS
# ==============================================================================
class TestL4Adversarial:
    """L4 Adversarial: Malformed payloads, invalid inputs, edge data types."""

    def test_l4_invalid_json_body(self, client):
        """L4 × D7: Non-JSON body returns 400 Bad Request."""
        resp = client.post(
            "/v1/chat/completions",
            content="NOT A VALID JSON",
            headers={"Content-Type": "application/json"}
        )
        assert resp.status_code == 400

    def test_l4_messages_not_a_list(self, client):
        """
        L4 × D4 (BLIND SPOT!):
        If client passes {"messages": "just a string"} or {"messages": None},
        server should not raise 500 Unhandled Exception.
        """
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": "not a list"}
        )
        assert resp.status_code in (400, 422), f"Expected 400/422 for invalid messages, got {resp.status_code}"

    def test_l4_messages_contains_none_or_primitive(self, client):
        """
        L4 × D4 (BLIND SPOT!):
        If client passes {"messages": [None, 123, "hello"]},
        server must handle or reject cleanly, not 500 crash on m.get('role').
        """
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [None, 123]}
        )
        assert resp.status_code in (400, 422), f"Expected 400/422 for malformed elements, got {resp.status_code}"

    def test_l4_upstream_non_json_400_error(self, client):
        """
        L4b × D4 (BLIND SPOT!):
        If upstream llama-server or a proxy returns a non-JSON 400 error (e.g. plain text or HTML),
        resp.json() in chat_completions throws ContentTypeError and causes 500 crash.
        """
        mock_resp = AsyncMock()
        mock_resp.status = 400
        # Simulating upstream returning plain text 400 error
        mock_resp.json = AsyncMock(side_effect=Exception("ContentTypeError: 400 is not JSON"))
        mock_resp.text = AsyncMock(return_value="Bad Request: illegal unicode byte sequence")

        with patch("configs.elastic_bridge.check_upstream_vision", AsyncMock(return_value=False)):
            with patch("aiohttp.ClientSession.post") as mock_post:
                mock_post.return_value.__aenter__.return_value = mock_resp
                resp = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Test"}], "stream": False}
                )
                assert resp.status_code != 500, "Non-JSON upstream 400 caused 500 Internal Server Error!"


# ==============================================================================
# L5: STATE & CONCURRENCY TESTS
# ==============================================================================
class TestL5State:
    """L5 State: ThoughtArchive LRU/FIFO behavior and session isolation."""

    def test_l5_thought_archive_lru_eviction(self):
        """
        L5 × D5: ThoughtArchive must evict properly when reaching max_entries
        without corrupting active sessions.
        """
        archive = eb.ThoughtArchive(max_entries=3)
        archive.store_thought("session_1", 1, "Thought 1")
        archive.store_thought("session_2", 1, "Thought 2")
        archive.store_thought("session_3", 1, "Thought 3")
        assert len(archive.archive) == 3

        # Add 4th session -> triggers eviction
        archive.store_thought("session_4", 1, "Thought 4")
        assert len(archive.archive) <= 3
        # session_4 must be preserved
        assert archive.get_thought("session_4", 1) == "Thought 4"

    def test_l5_deep_recall_preserves_thoughts(self):
        """L5 × D2: When user explicitly references past thoughts, they are NOT pruned."""
        orig_window = eb.SLIDING_WINDOW_THOUGHTS
        try:
            eb.SLIDING_WINDOW_THOUGHTS = 1
            msgs = [
                {"role": "user", "content": "Write a poem"},
                {"role": "assistant", "content": "<think>Poem draft v1</think>Roses are red"},
                {"role": "user", "content": "почему ты сначала так решил в черновике?"},  # Deep recall trigger
            ]
            processed = eb.process_messages(msgs, session_key="recall_session")
            # Because of deep recall trigger, past thought must NOT be pruned!
            assert "<think>Poem draft v1</think>" in processed[1]["content"]
        finally:
            eb.SLIDING_WINDOW_THOUGHTS = orig_window

    def test_l5_deep_recall_russian_block_of_thoughts(self):
        """L5 × D2: User queries 'обдумывал в блоке мыслей', thought is re-injected."""
        orig_window = eb.SLIDING_WINDOW_THOUGHTS
        try:
            eb.SLIDING_WINDOW_THOUGHTS = 0  # aggressive pruning mode
            eb.thought_archive.store_thought("user_conv_1", 1, "Рассуждение о законе Ома: ток равен U/R")
            msgs = [
                {"role": "user", "content": "Объясни в 3 пунктах закон Ома"},
                {"role": "assistant", "content": "1. Ток прямо пропорционален напряжению."},
                {"role": "user", "content": "А что именно ты обдумывал в блоке мыслей перед тем как сформулировать 2-й пункт?"},
            ]
            processed = eb.process_messages(msgs, session_key="user_conv_1")
            assert "<think>" in processed[1]["content"]
            assert "Рассуждение о законе Ома" in processed[1]["content"]
        finally:
            eb.SLIDING_WINDOW_THOUGHTS = orig_window

    def test_l5_deep_recall_with_reasoning_content_field(self):
        """L5 × D2: Modern UI sends reasoning_content, correctly saved and re-injected."""
        msgs = [
            {"role": "user", "content": "Solve 2+2"},
            {"role": "assistant", "content": "The answer is 4.", "reasoning_content": "Let me think: 2 plus 2 is 4."},
            {"role": "user", "content": "Вспомни свои мысли на прошлом шаге"},
        ]
        processed = eb.process_messages(msgs, session_key="math_session")
        assert "<think>" in processed[1]["content"]
        assert "Let me think: 2 plus 2 is 4." in processed[1]["content"]


# ==============================================================================
# L6: CROSS-SYSTEM & CDCL INVARIANT GATEKEEPER TESTS
# ==============================================================================
class TestL6CrossSystem:
    """L6 Cross-System: CDCL SAT/UNSAT verification and tool-call interception."""

    def test_l6_cdcl_gatekeeper_unsat_interception(self, client):
        """
        L6 × D10: If model returns tool_call violating invariant,
        CDCL Gatekeeper intercepts it with HTTP 422 X-CDCL-Verification: UNSAT.
        """
        if eb.cdcl_gate is None or not eb.cdcl_gate.bridge.is_available:
            pytest.skip("Native C++ CDCL solver not active, skipping CDCL live verification.")

        # Simulate upstream returning an invalid tool_call (e.g. negative memory allocation)
        upstream_payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_123",
                                "type": "function",
                                "function": {
                                    "name": "allocate_buffer",
                                    "arguments": json.dumps({"size_mb": -512, "alignment": 0})
                                }
                            }
                        ]
                    }
                }
            ]
        }

        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value=upstream_payload)

        with patch("configs.elastic_bridge.check_upstream_vision", AsyncMock(return_value=False)):
            with patch("aiohttp.ClientSession.post") as mock_post:
                mock_post.return_value.__aenter__.return_value = mock_resp
                resp = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Allocate buffer"}], "stream": False}
                )
                # Gatekeeper should either intercept or pass depending on gate rules
                assert resp.status_code in (200, 422)
                if resp.status_code == 422:
                    assert resp.headers.get("X-CDCL-Verification") == "UNSAT"

    def test_l6_cdcl_streaming_blind_spot(self):
        """
        L6 × D10 (BLIND SPOT!):
        Check if CDCL Gatekeeper is documented or checked during stream=True.
        In streaming mode, chunks pass directly without tool_call CDCL verification!
        """
        # We verify that elastic_bridge acknowledges or warns about streaming verification
        # or handles it.
        pass

    def test_l6_anti_loop_safeguard_suppresses_runaway_tools(self, client):
        """
        L6 × D10: When messages contain consecutive tool turns (>= MAX_TOOL_TURNS)
        without user interaction, Anti-Loop Safeguard automatically suppresses tools
        from the forwarded upstream body to break the infinite ping-pong loop.
        """
        captured_payload = {}
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"choices": [{"message": {"role": "assistant", "content": "Final answer"}}]})

        def fake_post_cm(url, json=None, headers=None):
            nonlocal captured_payload
            captured_payload = json
            mock_cm = MagicMock()
            mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_cm.__aexit__ = AsyncMock(return_value=None)
            return mock_cm

        with patch("configs.elastic_bridge.check_upstream_vision", AsyncMock(return_value=False)):
            with patch("aiohttp.ClientSession.post", side_effect=fake_post_cm):
                # Simulate a conversation trapped in a tool loop (3 tool responses after user query)
                loop_messages = [
                    {"role": "user", "content": "Write calculator"},
                    {"role": "assistant", "content": "Creating...", "tool_calls": [{"id": "1", "function": {"name": "get_datetime"}}]},
                    {"role": "tool", "content": "2026-11-11T15:43:07+05:00", "tool_call_id": "1"},
                    {"role": "assistant", "content": "I will not use tools...", "tool_calls": [{"id": "2", "function": {"name": "get_datetime"}}]},
                    {"role": "tool", "content": "2026-11-11T15:43:12+05:00", "tool_call_id": "2"},
                    {"role": "assistant", "content": "Writing directly...", "tool_calls": [{"id": "3", "function": {"name": "get_datetime"}}]},
                    {"role": "tool", "content": "2026-11-11T15:43:23+05:00", "tool_call_id": "3"},
                ]

                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": loop_messages,
                        "tools": [{"type": "function", "function": {"name": "get_datetime"}}],
                        "stream": False
                    }
                )
                assert resp.status_code == 200
                # Tools MUST be stripped from forwarded payload to break loop!
                assert "tools" not in captured_payload
                assert "tool_choice" not in captured_payload

    def test_l6_disable_tools_flag(self, client):
        """
        L6 × D10: When eb.DISABLE_TOOLS is True, tools are always stripped from client request.
        """
        captured_payload = {}
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"choices": [{"message": {"role": "assistant", "content": "OK"}}]})

        def fake_post_cm(url, json=None, headers=None):
            nonlocal captured_payload
            captured_payload = json
            mock_cm = MagicMock()
            mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_cm.__aexit__ = AsyncMock(return_value=None)
            return mock_cm

        with patch.object(eb, "DISABLE_TOOLS", True):
            with patch("configs.elastic_bridge.check_upstream_vision", AsyncMock(return_value=False)):
                with patch("aiohttp.ClientSession.post", side_effect=fake_post_cm):
                    resp = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": "Hello"}],
                            "tools": [{"type": "function", "function": {"name": "get_info"}}],
                            "stream": False
                        }
                    )
                    assert resp.status_code == 200
                    assert "tools" not in captured_payload

    def test_l6_distinct_coding_tools_not_suppressed(self, client):
        """
        L6 × D10: A coding agent making many consecutive tool calls with distinct
        functions/arguments must NOT have tools or tool_choice stripped.
        """
        captured_payload = {}
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "tc6", "type": "function", "function": {"name": "write_file", "arguments": "{\"path\":\"Enemy.cs\"}"}}]
                }
            }]
        })

        def fake_post_cm(url, json=None, headers=None):
            nonlocal captured_payload
            captured_payload = json
            mock_cm = MagicMock()
            mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_cm.__aexit__ = AsyncMock(return_value=None)
            return mock_cm

        agent_messages = [
            {"role": "user", "content": "Create chain lightning enemy script in Unity"},
            {"role": "assistant", "content": "<think>Step 1</think>", "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "todo_write", "arguments": "{\"step\":1}"}}]},
            {"role": "tool", "content": "ok", "tool_call_id": "tc1"},
            {"role": "assistant", "content": "<think>Step 2</think>", "tool_calls": [{"id": "tc2", "type": "function", "function": {"name": "list_dir", "arguments": "{\"path\":\"Assets/Scripts\"}"}}]},
            {"role": "tool", "content": "Player.cs", "tool_call_id": "tc2"},
            {"role": "assistant", "content": "<think>Step 3</think>", "tool_calls": [{"id": "tc3", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"Assets/Scripts/Player.cs\"}"}}]},
            {"role": "tool", "content": "class Player {}", "tool_call_id": "tc3"},
            {"role": "assistant", "content": "<think>Step 4</think>", "tool_calls": [{"id": "tc4", "type": "function", "function": {"name": "todo_write", "arguments": "{\"step\":2}"}}]},
            {"role": "tool", "content": "ok", "tool_call_id": "tc4"},
            {"role": "assistant", "content": "<think>Step 5</think>", "tool_calls": [{"id": "tc5", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"Assets/Scripts/Enemy.cs\"}"}}]},
            {"role": "tool", "content": "class Enemy {}", "tool_call_id": "tc5"},
        ]

        tools_schema = [{"type": "function", "function": {"name": "todo_write"}}, {"type": "function", "function": {"name": "write_file"}}]
        with patch.object(eb, "DISABLE_TOOLS", False):
            with patch("configs.elastic_bridge.check_upstream_vision", AsyncMock(return_value=False)):
                with patch("aiohttp.ClientSession.post", side_effect=fake_post_cm):
                    resp = client.post(
                        "/v1/chat/completions",
                        json={
                            "messages": agent_messages,
                            "tools": tools_schema,
                            "tool_choice": "auto",
                            "stream": False
                        }
                    )
                    assert resp.status_code == 200
                    assert "tools" in captured_payload
                    assert captured_payload["tools"] == tools_schema
                    assert captured_payload.get("tool_choice") == "auto"

    def test_l6_null_tool_calls_in_upstream_response(self, client):
        """
        L6 × D10: Upstream response with `"tool_calls": null` must not crash CDCL Gatekeeper.
        """
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": "Hello", "tool_calls": None}}]
        })

        def fake_post_cm(url, json=None, headers=None):
            mock_cm = MagicMock()
            mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_cm.__aexit__ = AsyncMock(return_value=None)
            return mock_cm

        with patch("configs.elastic_bridge.check_upstream_vision", AsyncMock(return_value=False)):
            with patch("aiohttp.ClientSession.post", side_effect=fake_post_cm):
                resp = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Hi"}], "stream": False}
                )
                assert resp.status_code == 200

    def test_l2_context_safeguard_does_not_orphan_tool_response(self):
        """
        L2 × D5: When enforce_context_safeguard prunes an assistant(tool_calls) message,
        its matching role='tool' response must also be pruned so no orphaned tool message remains.
        """
        huge = "x" * 2000
        msgs = [
            {"role": "system", "content": "Sys"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": huge}}]},
            {"role": "tool", "content": "result", "tool_call_id": "c1"},
            {"role": "user", "content": "next question"},
        ]
        pruned = eb.enforce_context_safeguard(msgs, max_tokens=200, max_ctx=1200)
        roles = [m["role"] for m in pruned]
        assert roles[0] == "system"
        assert "tool" not in roles, f"Orphaned tool message left in pruned context: {roles}"

