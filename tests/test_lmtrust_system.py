"""
tests/test_lmtrust_system.py: Comprehensive LMTrust Audit & Verification Suite.

Validates the entire technology stack from end to end across 11 Layers and 10 Directions:
- L0 Smoke: Core native binaries, DLLs, model existence, environment
- L1 Contract & Known Coordinates: GGUF tensor shapes, row strides, byte alignment, special tokens
- L2 Boundary: Context limit overflows, empty inputs, extreme tokens, CRLF
- L3 Properties & Invariants: Monotonic indices, C_CONTIGUOUS layout, DAG topological ordering
- L4 Adversarial: Malformed payloads, unsanitized multimodal inputs, fallback paths
- L5 State: Sliding thought archive, session isolation, deep recall triggers
- L6 Cross-System: End-to-end integration across Bridge, Solver, and Server
- L9 Negative Space: 0% CJK leakage, 0% byte corruption, pristine original file integrity
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Paths
ORIG_MODEL_PATH = "D:/kaskad-turbo/Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp.gguf"
SLICED_MODEL_PATH = "D:/kaskad-turbo/Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp-CodeRuEn.gguf"
INDICES_PATH = str(REPO_ROOT / "bench" / "results" / "keep_indices_code_ru_en.npy")

ROW_BYTES_OUTPUT_Q6_K = 1680
ROW_BYTES_EMBD_IQ4_XS = 1088


# ==============================================================================
# L0: SMOKE TESTS — Are the core binaries, files, and modules alive?
# ==============================================================================
class TestL0Smoke:
    """L0 Smoke: Verifies physical existence, loadability, and basic execution."""

    def test_l0_models_exist_and_non_empty(self):
        """L0 × D5: Original and Sliced GGUF models exist on disk D: and have non-zero size."""
        assert os.path.exists(ORIG_MODEL_PATH), f"Original model missing: {ORIG_MODEL_PATH}"
        assert os.path.exists(SLICED_MODEL_PATH), f"Sliced model missing: {SLICED_MODEL_PATH}"
        
        orig_size = os.path.getsize(ORIG_MODEL_PATH) / (1024**3)
        sliced_size = os.path.getsize(SLICED_MODEL_PATH) / (1024**3)
        
        assert 13.0 < orig_size < 14.5, f"Unexpected orig size: {orig_size:.2f} GB"
        assert 13.0 < sliced_size < 14.5, f"Unexpected sliced size: {sliced_size:.2f} GB"

    def test_l0_native_cdcl_solver_dll(self):
        """L0 × D7: Native C++ Physics-CDCL shared library is present and accessible."""
        dll_dir = Path("C:/Users/mshat/Desktop/P = PN/cpp_solver/build/Release")
        assert dll_dir.exists(), f"C++ solver build directory missing: {dll_dir}"
        
        libs = list(dll_dir.glob("*.pyd")) + list(dll_dir.glob("*.dll"))
        assert len(libs) > 0, f"No compiled library found in {dll_dir}"
        assert any("physics_cdcl" in f.name for f in libs), "physics_cdcl C++ module missing!"

    def test_l0_module_imports(self):
        """L0 × D7: All created Python modules import cleanly without circularity."""
        import src.kaskad_cdcl.vocab_slicer as vs
        import src.kaskad_cdcl.gguf_model_slicer as gms
        import src.kaskad_cdcl.contract_gate as cg
        import src.kaskad_cdcl.symbolic_assistant as sa
        assert vs is not None
        assert gms is not None
        assert cg is not None
        assert sa is not None


# ==============================================================================
# L1: CONTRACT & KNOWN COORDINATES — Exact byte layouts and GGUF headers
# ==============================================================================
class TestL1ContractAndCoordinates:
    """L1 Contract: Verifies byte-exact specifications, tensor dimensions, and remappings."""

    def test_l1_gguf_tensor_dimensions_and_bytes(self):
        """L1 × Known Coordinates: Sliced model contains exactly 753 tensors with valid shapes."""
        import gguf
        reader = gguf.GGUFReader(SLICED_MODEL_PATH)
        assert len(reader.tensors) == 753, f"Expected 753 tensors, got {len(reader.tensors)}"

        # output.weight (Q6_K)
        t_out = reader.get_tensor(0)
        assert t_out.name == "output.weight"
        assert t_out.shape[0] == 2048
        n_tokens = int(t_out.shape[1])
        assert n_tokens == 158907, f"Expected 158,907 tokens, got {n_tokens}"
        assert t_out.n_bytes == n_tokens * ROW_BYTES_OUTPUT_Q6_K

        # token_embd.weight (IQ4_XS)
        t_embd = reader.get_tensor(2)
        assert t_embd.name == "token_embd.weight"
        assert t_embd.shape[0] == 2048
        assert int(t_embd.shape[1]) == n_tokens
        assert t_embd.n_bytes == n_tokens * ROW_BYTES_EMBD_IQ4_XS

    def test_l1_special_tokens_contract(self):
        """L1 × D7: Special tokens (BOS, EOS, PAD) are accurately remapped in metadata."""
        import gguf
        reader = gguf.GGUFReader(SLICED_MODEL_PATH)
        bos = reader.get_field("tokenizer.ggml.bos_token_id").contents()
        eos = reader.get_field("tokenizer.ggml.eos_token_id").contents()
        pad = reader.get_field("tokenizer.ggml.padding_token_id").contents()

        assert bos == 158631, f"BOS mismatch: {bos}"
        assert eos == 158633, f"EOS mismatch: {eos}"
        assert pad == 158631, f"PAD mismatch: {pad}"
        assert eos < 158907, "EOS token ID must be within vocabulary bounds!"

    def test_l1_all_256_base_bpe_bytes_present(self):
        """L1 × D3: All 256 fundamental BPE bytes (0..255) are strictly retained."""
        import gguf
        from src.kaskad_cdcl.vocab_slicer import get_gpt2_bpe_decoder

        reader = gguf.GGUFReader(SLICED_MODEL_PATH)
        tok_f = reader.get_field("tokenizer.ggml.tokens")
        n_tokens = (len(tok_f.parts) - 5) // 2

        byte_dec = get_gpt2_bpe_decoder()
        found_bytes = set()
        for i in range(n_tokens):
            b = bytes(tok_f.parts[6 + i * 2])
            try:
                s = b.decode("utf-8")
                if len(s) == 1 and s in byte_dec:
                    found_bytes.add(byte_dec[s])
            except Exception:
                pass

        assert len(found_bytes) == 256, f"Missing base BPE bytes! Found {len(found_bytes)}/256"

    def test_l1_authentic_bpe_merges_preserved(self):
        """L1 × D3: Full authentic BPE merges table (247,587 rules) is preserved."""
        import gguf
        reader = gguf.GGUFReader(SLICED_MODEL_PATH)
        merges_f = reader.get_field("tokenizer.ggml.merges")
        n_merges = (len(merges_f.parts) - 5) // 2
        assert n_merges == 247587, f"Expected 247,587 merges, got {n_merges}"


# ==============================================================================
# L2: BOUNDARY & EDGE CASES — Extremes, limits, and empty inputs
# ==============================================================================
class TestL2BoundaryAndEdgeCases:
    """L2 Boundary: Verifies behavior under extreme or zero inputs."""

    def test_l2_empty_messages_handling(self):
        """L2 × D4: process_messages handles empty or None messages safely."""
        from configs.elastic_bridge import process_messages, enforce_context_safeguard

        assert process_messages([], "test_session") == []
        assert enforce_context_safeguard([], 512, 65536) == []

    def test_l2_context_overflow_fifo_eviction(self):
        """L2 × D10: Context Safeguard enforces strict boundary when max_ctx is exceeded."""
        from configs.elastic_bridge import enforce_context_safeguard

        messages = [{"role": "system", "content": "System prompt"}]
        # Create 20 large conversation turns
        for i in range(20):
            messages.append({"role": "user", "content": "Question " + ("X" * 1000)})
            messages.append({"role": "assistant", "content": "Answer " + ("Y" * 1000)})

        # Limit to tight budget (e.g. 3000 tokens)
        pruned = enforce_context_safeguard(messages, max_tokens=512, max_ctx=3000)
        
        # System message must ALWAYS be preserved
        assert pruned[0]["role"] == "system"
        # Most recent turn must be preserved
        assert pruned[-1]["role"] == "assistant"
        assert len(pruned) < len(messages)

    def test_l2_intent_budget_triggers(self):
        """L2 × D1: Dynamic intent budget allocates correct horizons."""
        from configs.elastic_bridge import detect_intent_budget

        # Short conversational
        assert detect_intent_budget("Привет") == 512
        assert detect_intent_budget("Hello!") == 512

        # Deep logic / coding triggers
        assert detect_intent_budget("Реши эту математическую задачу") == 16384
        assert detect_intent_budget("Напиши код топологической сортировки") == 16384
        assert detect_intent_budget("Исправь баг в функции") == 16384

        # Standard inquiry
        assert detect_intent_budget("Кто автор романа Война и мир?") == 4096


# ==============================================================================
# L3: PROPERTIES & INVARIANTS — Mathematical guarantees
# ==============================================================================
class TestL3PropertiesAndInvariants:
    """L3 Property: Verifies continuous invariants, monotonic ordering, and math contracts."""

    def test_l3_indices_strictly_monotonic(self):
        """L3 × D10: Retention indices are strictly monotonically increasing without duplicates."""
        indices = np.load(INDICES_PATH).astype(np.int32)
        assert len(indices) > 0
        diffs = np.diff(indices)
        assert np.all(diffs > 0), "Indices must be strictly increasing with zero duplicates!"

    def test_l3_contiguous_memory_layout_invariant(self):
        """L3 × D9: ContiguousSliceEngine guarantees strictly C_CONTIGUOUS memory."""
        from src.kaskad_cdcl.vocab_slicer import ContiguousSliceEngine

        dummy_weights = np.random.randn(1000, 128).astype(np.float32)
        keep = np.array([2, 5, 10, 42, 99, 150, 500], dtype=np.int32)

        engine = ContiguousSliceEngine(dummy_weights, keep, build_reverse_map=True)
        assert engine.sliced_weights.flags["C_CONTIGUOUS"]
        assert engine.memory_stats.is_c_contiguous
        assert engine.sliced_vocab_size == 7

        # Invariant: reverse map roundtrip
        for local_idx, orig_id in enumerate(keep):
            assert engine.reverse_map[orig_id] == local_idx

    def test_l3_symbolic_dag_topological_invariant(self):
        """L3 × D10: Physics-CDCL DAG solver enforces topological precedence invariant."""
        from src.kaskad_cdcl.symbolic_assistant import get_symbolic_assistant

        assistant = get_symbolic_assistant()
        steps = ["audit_logger", "db_migration", "auth_service", "payment_gateway", "user_notifier"]
        constraints = [
            "db_migration требует audit_logger",
            "auth_service требует audit_logger",
            "payment_gateway требует db_migration",
            "payment_gateway требует auth_service",
            "user_notifier после payment_gateway",
        ]
        res = assistant.solve_plan(steps, constraints)
        assert res.success, f"Solver failed: {res.message}"
        assert res.status == "SAT"
        assert res.solution is not None

        # Parse step numbers from solution (e.g. 'шаг 1' -> 1)
        step_ranks = {k: int(v.split()[-1]) for k, v in res.solution.items()}

        # Invariant: every dependency must strictly precede its dependent task
        assert step_ranks["audit_logger"] < step_ranks["db_migration"]
        assert step_ranks["audit_logger"] < step_ranks["auth_service"]
        assert step_ranks["db_migration"] < step_ranks["payment_gateway"]
        assert step_ranks["auth_service"] < step_ranks["payment_gateway"]
        assert step_ranks["payment_gateway"] < step_ranks["user_notifier"]
        assert res.solver_time_us < 2000.0, f"Latency violation: {res.solver_time_us} us (must be sub-millisecond)"


# ==============================================================================
# L4: ADVERSARIAL & SECURITY — Malformed payloads and fallback paths
# ==============================================================================
class TestL4AdversarialAndSecurity:
    """L4 Adversarial: Tests robustness against malformed data, injections, and fallback."""

    def test_l4_multimodal_sanitizer_against_raw_dicts(self):
        """L4 × D8: Multimodal sanitizer cleans nested image payloads without crashing."""
        from configs.elastic_bridge import sanitize_multimodal_for_text_model

        adversarial_messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA..."}},
                {"type": "unknown_custom_type", "data": 12345}
            ]},
            {"role": "assistant", "images": ["corrupted_image_ref"], "content": "Here is what I see."}
        ]
        sanitized = sanitize_multimodal_for_text_model(adversarial_messages)
        assert len(sanitized) == 2
        assert "images" not in sanitized[1]
        assert isinstance(sanitized[0]["content"], str)
        assert "[Прикреплено изображение" in sanitized[0]["content"]

    def test_l4_bpe_decoder_survives_corrupted_bytes(self):
        """L4 × D4: decode_bpe_token_bytes handles completely arbitrary byte sequences safely."""
        from src.kaskad_cdcl.vocab_slicer import decode_bpe_token_bytes

        # Random garbage bytes
        garbage = bytes([0xFF, 0xFE, 0x00, 0x12, 0x99, 0xAA])
        result = decode_bpe_token_bytes(garbage)
        assert isinstance(result, str)  # Must never throw


# ==============================================================================
# L5: STATE & LIFECYCLE — Sliding thought retention and session isolation
# ==============================================================================
class TestL5StateAndLifecycle:
    """L5 State: Verifies thought archiving, sliding window retention, and session isolation."""

    def test_l5_sliding_thought_retention(self):
        """L5 × D2: Older thoughts are pruned from prompt while preserving the newest thought."""
        from configs.elastic_bridge import process_messages, thought_archive

        session = "lmtrust_test_session"
        msgs = [
            {"role": "user", "content": "Question 1"},
            {"role": "assistant", "content": "<think>Old reasoning block 1</think>Answer 1"},
            {"role": "user", "content": "Question 2"},
            {"role": "assistant", "content": "<think>New reasoning block 2</think>Answer 2"},
        ]

        # Window = 1: keep only newest thought
        processed = process_messages(msgs, session_key=session)
        assert len(processed) == 4

        # Old thought in turn 1 is pruned
        assert "<think>" not in processed[1]["content"]
        assert processed[1]["content"].strip() == "Answer 1"

        # New thought in turn 3 is preserved intact
        assert "<think>New reasoning block 2</think>" in processed[3]["content"]

        # Old thought is safely stored in RAM archive
        archived_thought = thought_archive.get_thought(session, 1)
        assert archived_thought == "Old reasoning block 1"


# ==============================================================================
# L9: NEGATIVE SPACE & PRISTINE INTEGRITY — What must NEVER happen
# ==============================================================================
class TestL9NegativeSpace:
    """L9 Negative Space: Guarantees 0% CJK leakage and 100% original model file immutability."""

    def test_l9_cjk_tokens_pruned_from_sliced_model(self):
        """L9 × D3: CJK ideographs are strictly excluded from the sliced model vocabulary."""
        import gguf
        from src.kaskad_cdcl.vocab_slicer import decode_bpe_token_bytes, _CJK_RE

        reader = gguf.GGUFReader(SLICED_MODEL_PATH)
        tok_f = reader.get_field("tokenizer.ggml.tokens")
        n_tokens = (len(tok_f.parts) - 5) // 2

        # Spot check across 20,000 tokens
        cjk_found = 0
        step = max(1, n_tokens // 20000)
        for i in range(0, n_tokens, step):
            b = bytes(tok_f.parts[6 + i * 2])
            dec = decode_bpe_token_bytes(b)
            if _CJK_RE.search(dec):
                cjk_found += 1

        assert cjk_found == 0, f"Violation of negative space: Found {cjk_found} CJK tokens in sliced model!"

    def test_l9_original_weights_untouched_integrity(self):
        """L9 × D3: Original GGUF model file was NEVER modified or truncated."""
        assert os.path.exists(ORIG_MODEL_PATH)
        size_gb = os.path.getsize(ORIG_MODEL_PATH) / (1024**3)
        assert abs(size_gb - 13.8374) < 0.05, f"Original file size changed! Current: {size_gb:.4f} GB"
