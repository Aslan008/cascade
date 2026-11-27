"""
scripts/slice_qwen_draft_core32k.py: Slices Qwen3.5-0.8B to Core-32k active vocabulary.
Output is placed on D:\LLM Models\Qwen3.5-0.8B-Core32k.Q4_K_M.gguf.
"""

import sys
import os
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.gguf_model_slicer import slice_gguf_model

SRC = r"D:\LLM Models\Qwen3.5-0.8B.Q4_K_M.gguf"
DST = r"D:\LLM Models\Qwen3.5-0.8B-Core32k.Q4_K_M.gguf"
INDICES = str(REPO_ROOT / "bench" / "results" / "keep_indices_core32k.npy")

def main():
    print(f"Starting Core-32k Vocabulary Slicing...")
    print(f"Source: {SRC}")
    print(f"Destination: {DST}")
    print(f"Indices: {INDICES}")
    
    t0 = time.perf_counter()
    res = slice_gguf_model(
        source_path=SRC,
        target_path=DST,
        indices_path=INDICES,
        dry_run=False
    )
    elapsed = time.perf_counter() - t0
    print(f"\nSlicing finished in {elapsed:.2f}s!")
    print(f"Result details: {res}")

if __name__ == "__main__":
    main()
