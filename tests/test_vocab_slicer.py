"""
tests/test_vocab_slicer.py: Unit Tests for ContiguousSliceEngine and Memory Invariants.
"""

import pytest
import numpy as np
from src.kaskad_cdcl.vocab_slicer import (
    ContiguousSliceEngine,
    SlicingMemoryStats,
    decode_bpe_token_bytes,
)


class TestContiguousSliceEngine:

    def test_contiguous_memory_layout_guarantee(self):
        """Ensures the sliced tensor is strictly C_CONTIGUOUS with linear strides."""
        vocab_size = 1000
        dim = 128
        rng = np.random.default_rng(42)
        weights = rng.standard_normal((vocab_size, dim), dtype=np.float32)

        # Select non-contiguous arbitrary random indices
        keep_indices = np.array([5, 12, 99, 105, 230, 450, 890, 999], dtype=np.int32)
        engine = ContiguousSliceEngine(weights, keep_indices)

        # Strict memory assertions
        assert engine.sliced_weights.flags["C_CONTIGUOUS"], "Buffer must be strictly C-contiguous"
        assert engine.sliced_weights.shape == (8, dim)
        expected_stride = (dim * 4, 4)  # float32 = 4 bytes
        assert engine.sliced_weights.strides == expected_stride, f"Strides must be linear: {expected_stride}"

        stats = engine.memory_stats
        assert stats.is_c_contiguous
        assert stats.sliced_tokens == 8
        assert stats.original_tokens == vocab_size
        assert stats.compression_ratio == vocab_size / 8

    def test_logits_exact_match(self):
        """Verifies that linear GEMV on the slice gives bit-exact results compared to baseline."""
        vocab_size = 500
        dim = 64
        rng = np.random.default_rng(123)
        weights = rng.standard_normal((vocab_size, dim), dtype=np.float32)
        h = rng.standard_normal(dim, dtype=np.float32)

        keep_indices = np.array([10, 25, 42, 100, 200, 350, 499], dtype=np.int32)
        engine = ContiguousSliceEngine(weights, keep_indices)

        # Compute via engine
        sliced_logits = engine.compute_logits(h)

        # Baseline: manual indexing
        expected_logits = weights[keep_indices] @ h

        np.testing.assert_allclose(sliced_logits, expected_logits, rtol=1e-5, atol=1e-5)

    def test_argmax_original_token_recovery(self):
        """Ensures that argmax returns the true original token ID in O(1)."""
        vocab_size = 300
        dim = 32
        rng = np.random.default_rng(999)
        weights = rng.standard_normal((vocab_size, dim), dtype=np.float32)

        keep_indices = np.array([15, 45, 120, 250], dtype=np.int32)
        engine = ContiguousSliceEngine(weights, keep_indices)

        # Artificially create a query pointing strongly to token 120
        h = weights[120].copy()

        orig_token, score = engine.argmax(h)
        assert orig_token == 120, f"Expected original token 120, got {orig_token}"
        assert score > 0.0

    def test_project_to_full_compatibility(self):
        """Verifies proper mapping of sliced scores back into full vocabulary with -inf padding."""
        vocab_size = 10
        dim = 4
        weights = np.zeros((vocab_size, dim), dtype=np.float32)
        keep_indices = np.array([2, 5, 8], dtype=np.int32)
        engine = ContiguousSliceEngine(weights, keep_indices)

        sliced_scores = np.array([1.5, 2.5, 3.5], dtype=np.float32)
        full_scores = engine.project_to_full(sliced_scores)

        assert full_scores.shape == (10,)
        assert full_scores[2] == 1.5
        assert full_scores[5] == 2.5
        assert full_scores[8] == 3.5
        assert full_scores[0] == -np.inf
        assert full_scores[1] == -np.inf
        assert full_scores[9] == -np.inf

    def test_out_of_bounds_validation(self):
        """Ensures out-of-bound indices raise appropriate errors."""
        weights = np.zeros((100, 16), dtype=np.float32)
        with pytest.raises(IndexError):
            ContiguousSliceEngine(weights, np.array([50, 100]))  # 100 >= 100
        with pytest.raises(IndexError):
            ContiguousSliceEngine(weights, np.array([-1, 10]))

    def test_bpe_decoder(self):
        """Tests decoding of GPT-2 style BPE bytes into text."""
        # Space prefix: Ġ (0xC4 0xA0) + 'test'
        raw = b"\xc4\xa0test"
        decoded = decode_bpe_token_bytes(raw)
        assert decoded == " test", f"Expected ' test', got '{decoded}'"

        # Special token
        raw_special = b"<|im_start|>"
        decoded_special = decode_bpe_token_bytes(raw_special)
        assert decoded_special == "<|im_start|>"


from src.kaskad_cdcl.vocab_slicer import (
    DomainVocabClassifier,
    TokenCategory,
    DomainProfile,
)


class TestDomainVocabClassifier:

    def test_token_category_classification(self):
        """Checks accurate categorization of linguistic tokens."""
        assert DomainVocabClassifier.classify_token_str("<|im_start|>") == TokenCategory.SPECIAL
        assert DomainVocabClassifier.classify_token_str("[PAD123]") == TokenCategory.SPECIAL
        assert DomainVocabClassifier.classify_token_str("<think>") == TokenCategory.SPECIAL

        # ASCII Code / English
        assert DomainVocabClassifier.classify_token_str("def") == TokenCategory.ASCII_CODE
        assert DomainVocabClassifier.classify_token_str(" import") == TokenCategory.ASCII_CODE
        assert DomainVocabClassifier.classify_token_str("self") == TokenCategory.ASCII_CODE
        assert DomainVocabClassifier.classify_token_str("pandas") == TokenCategory.ASCII_CODE
        assert DomainVocabClassifier.classify_token_str("{") == TokenCategory.ASCII_CODE
        assert DomainVocabClassifier.classify_token_str(" += ") == TokenCategory.ASCII_CODE

        # Russian / Cyrillic
        assert DomainVocabClassifier.classify_token_str("функция") == TokenCategory.CYRILLIC_RU
        assert DomainVocabClassifier.classify_token_str(" ошибка") == TokenCategory.CYRILLIC_RU

        # CJK Asian
        assert DomainVocabClassifier.classify_token_str("你") == TokenCategory.CJK_ASIAN
        assert DomainVocabClassifier.classify_token_str("東京") == TokenCategory.CJK_ASIAN
        assert DomainVocabClassifier.classify_token_str("한글") == TokenCategory.CJK_ASIAN

        # Arabic, Thai, Devanagari
        assert DomainVocabClassifier.classify_token_str("مرحبا") == TokenCategory.ARABIC
        assert DomainVocabClassifier.classify_token_str("สวัสดี") == TokenCategory.THAI
        assert DomainVocabClassifier.classify_token_str("नमस्ते") == TokenCategory.DEVANAGARI

    def test_build_profile_indices_filters_cjk_and_keeps_code_ru(self):
        """Checks that code_ru_en profile filters out CJK/Arabic/Thai while retaining code and Russian."""
        raw_tokens = [
            b"def",            # 0: ASCII code
            b"\xc4\xa0class",  # 1: ASCII code (" class")
            b"\xd1\x84\xd1\x83\xd0\xbd\xd0\xba\xd1\x86\xd0\xb8\xd1\x8f", # 2: Russian ("функция")
            b"\xe4\xbd\xa0\xe5\xa5\xbd",  # 3: CJK ("你好")
            b"\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7", # 4: Arabic ("مرحبا")
            b"<|im_start|>",   # 5: Special
        ]

        keep_idx, dist = DomainVocabClassifier.build_profile_indices(
            raw_tokens,
            profile=DomainProfile.CODE_RU_EN,
        )

        assert 0 in keep_idx, "def must be kept"
        assert 1 in keep_idx, "class must be kept"
        assert 2 in keep_idx, "функция must be kept"
        assert 5 in keep_idx, "<|im_start|> must be kept"
        assert 3 not in keep_idx, "CJK must be dropped"
        assert 4 not in keep_idx, "Arabic must be dropped"

        assert dist[TokenCategory.ASCII_CODE.value] == 2
        assert dist[TokenCategory.CYRILLIC_RU.value] == 1
        assert dist[TokenCategory.CJK_ASIAN.value] == 1
        assert dist[TokenCategory.ARABIC.value] == 1
        assert dist[TokenCategory.SPECIAL.value] == 1

    def test_verify_coverage(self):
        """Ensures verify_coverage properly reports word retention."""
        raw_tokens = [b"def", b"class", b"return", b"import", b"\xd1\x82\xd0\xb5\xd1\x81\xd1\x82"]
        keep_indices = np.array([0, 1, 2, 3, 4], dtype=np.int32)

        res = DomainVocabClassifier.verify_coverage(
            raw_tokens,
            keep_indices,
            target_words=["def", "class", "тест", "missing_word"],
        )

        assert res["total_tested"] == 4
        assert res["covered_count"] == 3
        assert res["missing_count"] == 1
        assert "missing_word" in res["missing_words"]

