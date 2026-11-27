"""GGUF parsing test on a tiny synthetic file (no GPU, no real models)."""
import numpy as np
import pytest
from gguf import GGUFWriter

from kaskad_plan.ggufmeta import read_model

VOCAB, EMBD, FFN, LAYERS = 16, 8, 32, 2


@pytest.fixture()
def tiny_gguf(tmp_path):
    path = tmp_path / "tiny.Q8_0.gguf"
    w = GGUFWriter(str(path), "llama")
    w.add_block_count(LAYERS)
    w.add_embedding_length(EMBD)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_context_length(128)
    w.add_vocab_size(VOCAB)

    f32 = np.float32
    w.add_tensor("token_embd.weight", np.zeros((VOCAB, EMBD), f32))
    for i in range(LAYERS):
        w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((EMBD, EMBD), f32))
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.zeros((EMBD,), f32))
        w.add_tensor(f"blk.{i}.ffn_up.weight", np.zeros((FFN, EMBD), f32))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", np.zeros((FFN, EMBD), f32))
        w.add_tensor(f"blk.{i}.ffn_down.weight", np.zeros((EMBD, FFN), f32))
    w.add_tensor("output.weight", np.zeros((VOCAB, EMBD), f32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_read_model(tiny_gguf):
    m = read_model(tiny_gguf)
    assert m.arch == "llama"
    assert m.n_layer == LAYERS
    assert m.n_embd == EMBD
    assert m.n_head == 2 and m.n_head_kv == 1
    assert m.head_dim == EMBD // 2  # derived: no explicit key_length written
    assert m.vocab_size == VOCAB
    assert m.quant == "Q8_0"  # from file name

    ffn_bytes_per_block = 3 * FFN * EMBD * 4
    assert m.ffn_per_block == [ffn_bytes_per_block] * LAYERS
    assert m.groups["ffn_matrices"] == ffn_bytes_per_block * LAYERS
    assert m.groups["token_embd"] == VOCAB * EMBD * 4
    assert m.groups["output"] == VOCAB * EMBD * 4
    assert m.resident_bytes == m.tensor_total - m.groups["token_embd"]
    assert m.gpu_mandatory_bytes == m.resident_bytes - m.groups["ffn_matrices"]
    assert not m.is_moe and not m.has_mtp  # plain dense model


def test_model_slug():
    from kaskad_plan.ggufmeta import model_slug
    assert model_slug(r"D:\LLM Models\Qwen3.6-27B-Q3_K_S.gguf") == "Qwen3.6-27B-Q3_K_S"
    assert model_slug("weird name (1)+x.gguf") == "weird-name-1-x"


@pytest.fixture()
def tiny_moe_gguf(tmp_path):
    path = tmp_path / "tiny-moe.Q4_K_M.gguf"
    w = GGUFWriter(str(path), "llama")
    w.add_block_count(LAYERS)
    w.add_embedding_length(EMBD)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_context_length(128)
    w.add_vocab_size(VOCAB)
    w.add_expert_count(8)
    w.add_expert_used_count(2)

    f32 = np.float32
    NEXP = 8
    w.add_tensor("token_embd.weight", np.zeros((VOCAB, EMBD), f32))
    for i in range(LAYERS):
        w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((EMBD, EMBD), f32))
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.zeros((EMBD,), f32))
        w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", np.zeros((NEXP, EMBD), f32))
        # 3D expert stacks: [n_expert, ...]
        w.add_tensor(f"blk.{i}.ffn_up_exps.weight", np.zeros((NEXP, FFN, EMBD), f32))
        w.add_tensor(f"blk.{i}.ffn_gate_exps.weight", np.zeros((NEXP, FFN, EMBD), f32))
        w.add_tensor(f"blk.{i}.ffn_down_exps.weight", np.zeros((NEXP, EMBD, FFN), f32))
        # Shared experts (shexp) — always active, small, should be GPU-mandatory
        w.add_tensor(f"blk.{i}.ffn_up_shexp.weight", np.zeros((FFN, EMBD), f32))
        w.add_tensor(f"blk.{i}.ffn_gate_shexp.weight", np.zeros((FFN, EMBD), f32))
        w.add_tensor(f"blk.{i}.ffn_down_shexp.weight", np.zeros((EMBD, FFN), f32))
        w.add_tensor(f"blk.{i}.ffn_gate_inp_shexp.weight", np.zeros((1, EMBD), f32))
    w.add_tensor("output.weight", np.zeros((VOCAB, EMBD), f32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_read_moe_model(tiny_moe_gguf):
    m = read_model(tiny_moe_gguf)
    assert m.is_moe and m.n_expert == 8 and m.n_expert_used == 2
    assert m.active_frac == 2 / 8
    exps_per_block = 3 * 8 * FFN * EMBD * 4
    assert m.exps_per_block == [exps_per_block] * LAYERS
    assert m.groups["ffn_exps"] == exps_per_block * LAYERS
    assert m.groups["ffn_matrices"] == 0  # experts are not counted as dense FFN
    # Shared experts (shexp) are in a separate group, NOT in ffn_exps.
    # ffn_gate_inp_shexp is a router (not matched by FFN_SHEXP_RE) -> "other".
    shexp_per_block = 3 * FFN * EMBD * 4  # up + gate + down only
    assert m.shexp_total == m.groups["shared_experts"]
    assert m.shexp_total > 0
    assert m.shexp_per_block == [shexp_per_block] * LAYERS
    # router (ffn_gate_inp) is small and NOT an offload candidate
    assert m.offload_total == m.groups["ffn_exps"]
    assert m.offload_per_block == m.exps_per_block
    # Shared experts are GPU-mandatory (included in gpu_mandatory_bytes)
    assert m.gpu_mandatory_bytes == m.resident_bytes - m.offload_total
