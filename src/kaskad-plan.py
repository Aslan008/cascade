"""Thin launcher: python src\\kaskad-plan.py --model <gguf> [...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kaskad_plan.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
