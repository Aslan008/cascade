"""Minimal GGUF header parser for remote files (HTTP Range).

Lets us inspect a multi-GB GGUF by downloading only its header, without
materializing a padded stub on disk. Used to locate the MTP (nextn) block
inside a donor file before fetching just those bytes.
"""
from __future__ import annotations

import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# GGUF value type codes
(UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY,
 UINT64, INT64, FLOAT64) = range(13)

_FMT = {UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h", UINT32: "<I",
        INT32: "<i", FLOAT32: "<f", BOOL: "<?", UINT64: "<Q", INT64: "<q",
        FLOAT64: "<d"}
_SIZE = {UINT8: 1, INT8: 1, UINT16: 2, INT16: 2, UINT32: 4, INT32: 4,
         FLOAT32: 4, BOOL: 1, UINT64: 8, INT64: 8, FLOAT64: 8}

# ggml type -> (block size in elements, bytes per block)
GGML_TYPE_INFO = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    30: (1, 2),     # BF16
}


@dataclass
class RemoteTensor:
    name: str
    dims: list[int]
    ggml_type: int
    rel_offset: int  # offset within the tensor-data area

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        blk, nb = GGML_TYPE_INFO.get(self.ggml_type, (1, 4))
        return self.n_elements // blk * nb


class _Cursor:
    def __init__(self, buf: bytes):
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise EOFError("header chunk too small — fetch more bytes")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def scalar(self, vtype: int):
        return struct.unpack(_FMT[vtype], self.take(_SIZE[vtype]))[0]

    def string(self) -> str:
        n = struct.unpack("<Q", self.take(8))[0]
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, vtype: int):
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            sub = struct.unpack("<I", self.take(4))[0]
            n = struct.unpack("<Q", self.take(8))[0]
            if sub == STRING:
                return [self.string() for _ in range(n)]
            size = _SIZE[sub]
            raw = self.take(size * n)
            return list(struct.unpack("<" + _FMT[sub][1] * n, raw))
        return self.scalar(vtype)


def parse_header(chunk: bytes) -> tuple[dict, list[RemoteTensor], int]:
    """Parse a GGUF header from the leading bytes of a file.

    Returns (metadata, tensors, data_start) where data_start is the absolute
    byte offset where tensor data begins.
    """
    c = _Cursor(chunk)
    if c.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = struct.unpack("<I", c.take(4))[0]
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors = struct.unpack("<Q", c.take(8))[0]
    n_kv = struct.unpack("<Q", c.take(8))[0]

    meta: dict = {}
    for _ in range(n_kv):
        key = c.string()
        vtype = struct.unpack("<I", c.take(4))[0]
        val = c.value(vtype)
        # keep long token lists out of memory-heavy printing
        meta[key] = val

    tensors: list[RemoteTensor] = []
    for _ in range(n_tensors):
        name = c.string()
        n_dims = struct.unpack("<I", c.take(4))[0]
        dims = list(struct.unpack("<" + "Q" * n_dims, c.take(8 * n_dims)))
        ggml_type = struct.unpack("<I", c.take(4))[0]
        offset = struct.unpack("<Q", c.take(8))[0]
        tensors.append(RemoteTensor(name, dims, ggml_type, offset))

    alignment = meta.get("general.alignment", 32)
    pad = (alignment - (c.pos % alignment)) % alignment
    return meta, tensors, c.pos + pad


def fetch_range(url: str, start: int, end: int, out: Path | None = None,
                chunk_mb: int = 8) -> bytes | Path:
    """Download bytes [start, end] inclusive; to memory or to a file."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        if out is None:
            return r.read()
        with open(out, "wb") as f:
            while True:
                buf = r.read(chunk_mb << 20)
                if not buf:
                    break
                f.write(buf)
        return out


def probe(url: str, header_mb: int = 48) -> tuple[dict, list[RemoteTensor], int]:
    """Fetch just the header of a remote GGUF and parse it."""
    chunk = fetch_range(url, 0, (header_mb << 20) - 1)
    return parse_header(chunk)
