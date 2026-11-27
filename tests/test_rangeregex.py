import re

import pytest

from kaskad_plan.rangeregex import ffn_cpu_pattern, range_regex


def _full(pattern: str, n: int) -> bool:
    return re.fullmatch(f"(?:{pattern})", str(n)) is not None


@pytest.mark.parametrize("lo,hi", [
    (0, 0), (0, 9), (0, 45), (0, 63), (5, 5), (3, 27), (10, 99),
    (23, 47), (40, 45), (0, 100), (17, 153), (99, 101), (0, 999),
])
def test_range_regex_spot(lo, hi):
    pat = range_regex(lo, hi)
    for n in range(0, max(hi * 2, 20) + 5):
        assert _full(pat, n) == (lo <= n <= hi), (lo, hi, n, pat)


def test_range_regex_exhaustive():
    """Every range within 0..150 matches exactly its integers (checked to 400)."""
    for lo in range(0, 151, 7):
        for hi in range(lo, 151, 7):
            pat = re.compile(f"(?:{range_regex(lo, hi)})")
            for n in range(0, 401):
                assert (pat.fullmatch(str(n)) is not None) == (lo <= n <= hi), \
                    (lo, hi, n)


def test_range_regex_rejects_bad_input():
    with pytest.raises(ValueError):
        range_regex(5, 4)
    with pytest.raises(ValueError):
        range_regex(-1, 4)


def test_phase0_pattern_reproduced():
    """The regex for CPU blocks 0..45 must equal the hand-written phase-0 one."""
    assert ffn_cpu_pattern(0, 45) == \
        r"blk\.([0-9]|[1-3][0-9]|4[0-5])\.ffn_(up|gate|down)=CPU"


def test_ffn_pattern_matches_tensor_names():
    pat = ffn_cpu_pattern(0, 45).rsplit("=", 1)[0]
    rx = re.compile(pat)
    assert rx.search("blk.0.ffn_up.weight")
    assert rx.search("blk.45.ffn_gate.weight")
    assert not rx.search("blk.46.ffn_down.weight")
    assert not rx.search("blk.63.ffn_up.weight")
    assert not rx.search("blk.12.attn_q.weight")
    assert not rx.search("blk.7.ffn_norm.weight")
