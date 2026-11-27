"""Regex generator for inclusive integer ranges.

Used to build llama.cpp `-ot` patterns like:
    blk\\.([0-9]|[1-3][0-9]|4[0-5])\\.ffn_(up|gate|down)=CPU
The produced alternation matches integers lo..hi exactly (no leading zeros)
and nothing else, assuming it is anchored by the surrounding pattern
(e.g. `blk\\.(...)\\.` provides both anchors).
"""


def _digit_class(lo: int, hi: int) -> str:
    if lo == hi:
        return str(lo)
    return f"[{lo}-{hi}]"


def _tail(k: int) -> str:
    if k == 0:
        return ""
    if k == 1:
        return "[0-9]"
    return f"[0-9]{{{k}}}"


def _same_len(a: str, b: str) -> list[str]:
    """Alternatives covering numbers a..b where a and b have equal length."""
    if a == b:
        return [a]
    if len(a) == 1:
        return [_digit_class(int(a), int(b))]
    if a[0] == b[0]:
        return [a[0] + alt for alt in _same_len(a[1:], b[1:])]

    k = len(a) - 1
    nines, zeros = "9" * k, "0" * k
    lo_d, hi_d = int(a[0]), int(b[0])
    out: list[str] = []

    if a[1:] == zeros:
        start = lo_d                      # lo prefix folds into the middle band
    else:
        out += [a[0] + alt for alt in _same_len(a[1:], nines)]
        start = lo_d + 1

    if b[1:] == nines:
        end = hi_d                        # hi prefix folds into the middle band
        tail_alts: list[str] = []
    else:
        tail_alts = [b[0] + alt for alt in _same_len(zeros, b[1:])]
        end = hi_d - 1

    if start <= end:
        out.append(_digit_class(start, end) + _tail(k))
    out += tail_alts
    return out


def range_regex(lo: int, hi: int) -> str:
    """Alternation (without outer parens) matching integers lo..hi inclusive."""
    if lo < 0 or hi < lo:
        raise ValueError(f"bad range: {lo}..{hi}")
    alts: list[str] = []
    a = lo
    while a <= hi:
        digits = len(str(a))
        upper = min(hi, 10 ** digits - 1)
        alts += _same_len(str(a), str(upper))
        a = upper + 1
    return "|".join(alts)


def ffn_cpu_pattern(cpu_lo: int, cpu_hi: int) -> str:
    """llama.cpp -ot pattern putting ffn_(up|gate|down) of blocks cpu_lo..cpu_hi on CPU."""
    rr = range_regex(cpu_lo, cpu_hi)
    return rf"blk\.({rr})\.ffn_(up|gate|down)=CPU"
