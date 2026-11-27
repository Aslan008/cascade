#!/usr/bin/env python3
"""
Test bit-exact 3-bit 128-element packing and unpacking for TBQ3.
24 bits (3 bytes) per 8 elements, 48 bytes for 128 elements.
"""

import numpy as np

def pack_tbq3(values: np.ndarray) -> bytes:
    """Pack 128 integer values in [0, 7] into 48 bytes."""
    assert len(values) == 128
    assert np.all((values >= 0) & (values <= 7))
    out = bytearray(48)
    for k in range(16):
        group = values[k*8 : (k+1)*8]
        # 24-bit integer
        val24 = 0
        for j in range(8):
            val24 |= (int(group[j]) & 7) << (3 * j)
        out[k*3 + 0] = val24 & 0xFF
        out[k*3 + 1] = (val24 >> 8) & 0xFF
        out[k*3 + 2] = (val24 >> 16) & 0xFF
    return bytes(out)

def unpack_tbq3_cuda_sim(packed: bytes) -> np.ndarray:
    """Simulate the CUDA 32-thread warp unpack logic."""
    assert len(packed) == 48
    unpacked = np.zeros(128, dtype=np.int32)
    # Pad with 1 byte so 32-bit read at offset 45 doesn't overflow buffer
    buf = packed + b'\x00\x00'

    for tid in range(32):
        k = tid >> 1
        shift_base = (tid & 1) * 12
        # read 32-bit word at 3*k
        offset = 3 * k
        w = int.from_bytes(buf[offset : offset + 4], byteorder='little')
        w = (w >> shift_base)

        c0 = (w >> 0) & 7
        c1 = (w >> 3) & 7
        c2 = (w >> 6) & 7
        c3 = (w >> 9) & 7

        base_idx = tid * 4
        unpacked[base_idx + 0] = c0
        unpacked[base_idx + 1] = c1
        unpacked[base_idx + 2] = c2
        unpacked[base_idx + 3] = c3

    return unpacked

def test_roundtrip():
    np.random.seed(42)
    for trial in range(100):
        orig = np.random.randint(0, 8, size=128, dtype=np.int32)
        packed = pack_tbq3(orig)
        assert len(packed) == 48, f"Expected 48 bytes, got {len(packed)}"
        rec = unpack_tbq3_cuda_sim(packed)
        np.testing.assert_array_equal(orig, rec, err_msg=f"Mismatch on trial {trial}!")
    print("✅ 100 trials passed! 3-bit 128-element codec is bit-exact with 48 bytes.")

if __name__ == "__main__":
    test_roundtrip()
