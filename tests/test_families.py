"""Family registry matching and speculation advice."""
from kaskad_plan.families import match, speculation_advice
from kaskad_plan.ggufmeta import ModelMeta


def mk(arch="llama", name="X", n_expert=0, nextn=0) -> ModelMeta:
    return ModelMeta(
        path="x.gguf", file_size=1, arch=arch, name=name, quant="Q4_K_M",
        n_layer=32, n_embd=4096, n_head=32, n_head_kv=8, head_dim=128,
        vocab_size=32000, ctx_train=8192, nextn_layers=nextn,
        n_expert=n_expert, n_expert_used=(2 if n_expert else 0),
        groups={"ffn_matrices": 0, "ffn_exps": 0, "attn": 0, "norms": 0,
                "token_embd": 0, "output": 0, "mtp_head": 0, "other": 0},
        ffn_per_block=[0] * 32, exps_per_block=[0] * 32)


def test_qwen_dense_recipe():
    rec = match(mk(arch="qwen3", name="Qwen3.6-27B"))
    assert "Qwen3" in rec.family and rec.mtp_available and rec.turbo_ok


def test_qwen_moe_recipe():
    rec = match(mk(arch="qwen3moe", name="Qwen3.6-35B-A3B", n_expert=128))
    assert "MoE" in rec.family


def test_gemma_no_mtp_but_draft():
    rec = match(mk(arch="gemma3", name="Gemma4-31B"))
    assert not rec.mtp_available and rec.draft_hint and rec.turbo_ok


def test_generic_fallback():
    rec = match(mk(arch="phi3", name="Phi-Whatever"))
    assert rec.family.startswith("generic")


def test_advice_prefers_native_mtp_in_file():
    m = mk(arch="qwen3", name="Qwen3.6-27B", nextn=1)
    assert "auto-enabled" in speculation_advice(m, match(m))


def test_advice_points_to_donor_when_absent():
    m = mk(arch="qwen3", name="Qwen3.6-27B")  # no nextn in file
    assert "available" in speculation_advice(m, match(m))


def test_advice_draft_for_gemma():
    m = mk(arch="gemma3", name="Gemma4-31B")
    assert "draft" in speculation_advice(m, match(m)).lower()


def test_bonsai_ternary_recipe():
    m = mk(arch="ternary", name="Ternary-Bonsai-2-27B-PQ2_0")
    rec = match(m)
    assert "Bonsai" in rec.family
    assert "100% GPU VRAM" in rec.notes
