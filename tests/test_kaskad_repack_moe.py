"""
tests/test_kaskad_repack_moe.py: Unit and Invariant Verification Tests
for SMT-Guided GGUF MoE Co-Activation Repacker.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_repack_moe import (
    compute_layer_expert_permutation,
    verify_permutation_equivalence,
)


class TestKaskadRepackMoE:
    """LMTrust Verification of MoE Co-Activation GGUF Repacker."""

    def test_l0_smoke_permutation_generation(self):
        """L0 Smoke: Permutation is generated and matches expected dimensions."""
        dim = 128
        n_exp = 32
        rng = np.random.default_rng(42)
        fake_router = rng.standard_normal((dim, n_exp)).astype(np.float32)

        perm = compute_layer_expert_permutation(fake_router, num_experts=n_exp, num_active=4)
        assert len(perm) == n_exp
        assert perm.dtype == np.int32

    def test_l1_contract_bijection_invariant(self):
        """L1 × D10: Permutation is a strict bijection (every expert appears exactly once)."""
        dim = 256
        n_exp = 64
        rng = np.random.default_rng(123)
        fake_router = rng.standard_normal((dim, n_exp)).astype(np.float32)

        perm = compute_layer_expert_permutation(fake_router, num_experts=n_exp, num_active=4)
        assert set(perm) == set(range(n_exp)), "Permutation must be a valid bijective permutation!"

    def test_l3_property_bit_exact_lossless_equivalence(self):
        """L3 × D3: Permuting router and expert weights preserves identical Top-K scores."""
        dim = 64
        n_exp = 16
        n_active = 4
        rng = np.random.default_rng(999)
        
        orig_router = rng.standard_normal((dim, n_exp)).astype(np.float32)
        orig_weights = rng.standard_normal((n_exp, dim, 128)).astype(np.float32)

        perm = compute_layer_expert_permutation(orig_router, num_experts=n_exp, num_active=n_active)

        # Apply permutation: columns of router and rows of expert weights
        perm_router = orig_router[:, perm]
        perm_weights = orig_weights[perm]

        # Verify equivalence
        is_equiv = verify_permutation_equivalence(
            orig_router=orig_router,
            orig_weights=orig_weights,
            perm_router=perm_router,
            perm_weights=perm_weights,
            num_active=n_active,
            num_tests=20,
        )
        assert is_equiv, "Permuted MoE model MUST compute numerically identical outputs!"
