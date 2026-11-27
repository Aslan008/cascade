"""Hardware probe (VRAM via nvidia-smi, RAM via WinAPI) and calib.json loader."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class HwProbe:
    vram_total_mib: int
    vram_used_mib: int
    ram_total_mib: int
    ram_avail_mib: int
    cpu_threads: int

    @property
    def vram_free_mib(self) -> int:
        return self.vram_total_mib - self.vram_used_mib


def _probe_vram() -> tuple[int, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {out.stderr.strip()}")
    first = out.stdout.strip().splitlines()[0]
    total, used = (int(x.strip()) for x in first.split(","))
    return total, used


def _probe_ram_windows() -> tuple[int, int]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise RuntimeError("GlobalMemoryStatusEx failed")
    return st.ullTotalPhys // (1 << 20), st.ullAvailPhys // (1 << 20)


def probe() -> HwProbe:
    vram_total, vram_used = _probe_vram()
    ram_total, ram_avail = _probe_ram_windows()
    return HwProbe(
        vram_total_mib=vram_total,
        vram_used_mib=vram_used,
        ram_total_mib=ram_total,
        ram_avail_mib=ram_avail,
        cpu_threads=os.cpu_count() or 8,
    )


def load_calib(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"calib.json not found at {p}; run phase 0 calibration first")
    return json.loads(p.read_text(encoding="utf-8"))


def load_overheads(path: str | Path) -> dict:
    """Per-model measured VRAM overheads (written by kaskad-setup); {} if absent."""
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def save_overhead_point(path: str | Path, model_file_size: int, name: str,
                        ctx: int, overhead_mib: float) -> None:
    """Insert/replace a measured (ctx -> overhead) point for a model."""
    data = load_overheads(path)
    entry = data.setdefault(str(model_file_size), {"name": name, "points": []})
    entry["name"] = name
    entry.setdefault("points", [])
    entry["points"] = [p for p in entry["points"] if int(p[0]) != ctx]
    entry["points"].append([ctx, round(float(overhead_mib), 1)])
    entry["points"].sort()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False),
                          encoding="utf-8")


def save_known_good(path: str | Path, model_file_size: int, name: str,
                    ctx: int, n_gpu_tail: int, mtp_n_max: int | None = None,
                    tps: float | None = None, kv_quant: str | None = None,
                    threads: int | None = None) -> None:
    """Pin a benchmark-validated (tail, n_max) config for a model+ctx.

    kaskad-run uses this to reproduce the fastest safe placement directly,
    bypassing the conservative formula.
    """
    data = load_overheads(path)
    entry = data.setdefault(str(model_file_size), {"name": name, "points": []})
    entry["name"] = name
    kg = entry.setdefault("known_good", {})
    rec: dict = {"n_gpu_tail": n_gpu_tail, "mtp_n_max": mtp_n_max, "tps": tps}
    if kv_quant:
        rec["kv_quant"] = kv_quant
    if threads:
        rec["threads"] = threads
    kg[str(ctx)] = rec
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False),
                          encoding="utf-8")


def get_known_good(overheads: dict, model_file_size: int, ctx: int) -> dict | None:
    entry = (overheads or {}).get(str(model_file_size))
    if entry and entry.get("known_good"):
        return entry["known_good"].get(str(ctx))
    return None
