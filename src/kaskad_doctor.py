"""kaskad doctor: pre-flight environment checks.

Verifies the things that silently ruin runs on this setup (learned the hard way
in phase 0): wrong CUDA build (cu13 gives Qwen3.6 garbage), missing cudart,
sysmem-fallback policy, laptop on battery, orphan VRAM, disk space for turbo
builds. Each check returns OK / WARN / FAIL with an actionable fix.

Pure classifiers (classify_*) are unit-tested without hardware; the probe_*
functions do the actual system calls.
"""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

OK, WARN, FAIL = "OK", "WARN", "FAIL"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


# ---------------------------------------------------------------- classifiers

def classify_cuda_variant(dll_imports: list[str]) -> tuple[str, str]:
    """cu12 required; cu13 is the known Qwen3.6 garbage-output trap."""
    imports = " ".join(dll_imports).lower()
    if "cudart64_12" in imports or "cublas64_12" in imports:
        return OK, "CUDA 12.x runtime (correct for Qwen3.6)"
    if "cudart64_13" in imports or "cublas64_13" in imports:
        return FAIL, "CUDA 13.x build detected — Qwen3.6 outputs garbage on cu13"
    return WARN, "could not determine CUDA runtime version from ggml-cuda.dll"


def classify_vram(used_mib: int, total_mib: int) -> tuple[str, str]:
    if used_mib <= 200:
        return OK, f"{used_mib}/{total_mib} MiB used (clean)"
    if used_mib <= 1000:
        return WARN, f"{used_mib} MiB already used — close GPU apps for full budget"
    return FAIL, f"{used_mib} MiB used — an orphan process likely holds VRAM"


def classify_power(on_ac: bool | None) -> tuple[str, str]:
    if on_ac is True:
        return OK, "on AC power"
    if on_ac is False:
        return FAIL, "on battery — sustained GPU+CPU load can brown-out (phase-0 crashes)"
    return WARN, "power source unknown"


def classify_power_plan(scheme_name: str) -> tuple[str, str]:
    s = scheme_name.lower()
    if any(k in s for k in ("high perf", "производительн", "ultimate", "максимальн")):
        return OK, f"power plan: {scheme_name}"
    return WARN, f"power plan '{scheme_name}' — prefer High performance for benches"


def classify_disk(free_gb: float, need_gb: float = 13.0) -> tuple[str, str]:
    if free_gb >= need_gb:
        return OK, f"{free_gb:.0f} GB free"
    if free_gb >= 2:
        return WARN, f"{free_gb:.0f} GB free — tight for turbo builds (~{need_gb:.0f} GB)"
    return FAIL, f"{free_gb:.1f} GB free — no room for turbo/MTP builds"


# --------------------------------------------------------------------- probes

def _dll_imports(dll: Path) -> list[str]:
    try:
        data = dll.read_bytes()
    except OSError:
        return []
    text = data.decode("latin-1", errors="ignore")
    return sorted(set(re.findall(r"(?:cudart64|cublas64|cublasLt64|nvrtc64)[\w.-]*\.dll",
                                 text)))


def probe_cuda_build(llama_dir: str) -> Check:
    d = Path(llama_dir)
    cli = d / "llama-server.exe"
    if not cli.exists():
        return Check("CUDA build", FAIL, f"llama-server.exe not found in {llama_dir}",
                     "download llama.cpp win-cuda-12.x and unzip to C:\\llama")
    st, detail = classify_cuda_variant(_dll_imports(d / "ggml-cuda.dll"))
    fix = ("re-download the cuda-12.x build (NOT 13.x)" if st == FAIL else "")
    return Check("CUDA build", st, detail, fix)


def probe_cudart(llama_dir: str) -> Check:
    d = Path(llama_dir)
    if (d / "cudart64_12.dll").exists() or (d / "cudart64_13.dll").exists():
        return Check("cudart runtime", OK, "cudart DLL present next to binaries")
    return Check("cudart runtime", FAIL, "no cudart64_*.dll in llama dir",
                 "download the paired cudart-*-cuda-12.x archive and unzip to C:\\llama")


def probe_vram() -> Check:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30)
        used, total = (int(x) for x in out.stdout.strip().splitlines()[0].split(","))
    except Exception as e:  # noqa: BLE001
        return Check("free VRAM", FAIL, f"nvidia-smi failed: {e}",
                     "check the NVIDIA driver / that the GPU is visible")
    st, detail = classify_vram(used, total)
    return Check("free VRAM", st, detail,
                 "taskkill /F /IM llama-server.exe (orphan server)" if st == FAIL else "")


def probe_power() -> Check:
    on_ac: bool | None = None
    try:
        class SPS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte),
                        ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte),
                        ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong),
                        ("BatteryFullLifeTime", ctypes.c_ulong)]
        sps = SPS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
            if sps.ACLineStatus in (0, 1):
                on_ac = sps.ACLineStatus == 1
    except Exception:  # noqa: BLE001
        pass
    st, detail = classify_power(on_ac)
    return Check("power source", st, detail,
                 "plug in the laptop before running" if st == FAIL else "")


def probe_power_plan() -> Check:
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"],
                             capture_output=True, text=True, timeout=15)
        m = re.search(r"\((.+)\)\s*$", out.stdout.strip())
        name = m.group(1) if m else out.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return Check("power plan", WARN, f"could not read: {e}")
    st, detail = classify_power_plan(name)
    return Check("power plan", st, detail,
                 "powercfg /setactive SCHEME_MIN (High performance)" if st == WARN else "")


def probe_disk(path: str = r"D:\kaskad-turbo") -> Check:
    root = Path(path)
    drive = root.drive + "\\" if root.drive else "C:\\"
    try:
        free_gb = shutil.disk_usage(drive).free / 1e9
    except OSError:
        drive = "C:\\"
        free_gb = shutil.disk_usage(drive).free / 1e9
    st, detail = classify_disk(free_gb)
    return Check(f"disk {drive}", st, detail,
                 "free space for turbo/MTP builds" if st != OK else "")


def probe_sysmem_fallback() -> Check:
    # Not reliably readable (NVIDIA per-app driver profile). Advisory only.
    return Check(
        "sysmem fallback", WARN,
        "cannot verify automatically",
        "NVIDIA panel -> Manage 3D settings -> 'CUDA - Sysmem Fallback Policy' "
        "-> 'Prefer No Sysmem Fallback' (иначе при переполнении VRAM тихая "
        "деградация вместо честного OOM)")


def probe_python_deps() -> Check:
    try:
        import gguf  # noqa: F401
        return Check("python deps", OK, "gguf importable")
    except ImportError:
        return Check("python deps", FAIL, "gguf not installed", "pip install gguf")


def run_all(llama_dir: str = r"C:\llama") -> list[Check]:
    return [
        probe_cuda_build(llama_dir),
        probe_cudart(llama_dir),
        probe_python_deps(),
        probe_vram(),
        probe_power(),
        probe_power_plan(),
        probe_disk(),
        probe_sysmem_fallback(),
    ]


ICON = {OK: "[OK]  ", WARN: "[WARN]", FAIL: "[FAIL]"}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="kaskad-doctor")
    ap.add_argument("--llama-dir", default=r"C:\llama")
    args = ap.parse_args(argv)

    print("=== kaskad doctor: проверка окружения ===\n")
    checks = run_all(args.llama_dir)
    worst_ok = True
    for c in checks:
        print(f"{ICON[c.status]} {c.name}: {c.detail}")
        if c.fix and c.status != OK:
            print(f"        -> {c.fix}")
        if c.status == FAIL:
            worst_ok = False

    fails = sum(c.status == FAIL for c in checks)
    warns = sum(c.status == WARN for c in checks)
    print(f"\nитог: {fails} FAIL, {warns} WARN, "
          f"{sum(c.status == OK for c in checks)} OK")
    if fails:
        print("есть блокеры — устраните FAIL перед запуском моделей")
    return 0 if worst_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
