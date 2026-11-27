"""kaskad-plan: tensor placement planner for dense LLMs on small-VRAM GPUs.

Phase 1 of project Kaskad. Reads GGUF metadata, probes the hardware, applies
the calibrated latency model (calib.json) and emits ready-to-run configs for
llama.cpp, KoboldCPP and Ollama.
"""
__version__ = "0.1.0"
