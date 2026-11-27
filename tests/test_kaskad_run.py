"""kaskad-run: server command assembly (no GPU, no server start)."""
from kaskad_plan.planner import Plan

import kaskad_run
from kaskad_run import PROFILES, build_server_cmd


class FakeModel:
    path = r"D:\m\target.gguf"


class FakeDraft:
    path = r"D:\m\draft.gguf"


def plan(ot: str | None, n_cpu_moe: int | None = None, is_moe: bool = False,
         kv_quant: str = "q8_0") -> Plan:
    return Plan(
        n_layer=64, n_gpu_tail=18, cpu_lo=0, cpu_hi=45, ot_pattern=ot,
        ctx=8192, threads=20, cpu_bytes=0, gpu_bytes=0,
        vram_breakdown_mib={}, pred_tps=6.2, pred_tps_spec=None,
        naive_ngl=None, pred_tps_naive=None, is_moe=is_moe, n_cpu_moe=n_cpu_moe,
        kv_quant=kv_quant, warnings=[],
    )


def test_profiles_complete():
    assert set(PROFILES) == {"coding", "chat", "fast", "longctx", "batch"}
    for p in PROFILES.values():
        assert p["ctx"] >= 4096 and "--temp" in p["sampler"]
    assert PROFILES["batch"]["np"] == 2
    assert PROFILES["fast"]["reasoning"] == "off"


def test_cmd_basic():
    cmd = build_server_cmd(r"C:\llama", FakeModel(), plan("X=CPU"),
                           PROFILES["coding"]["sampler"], 8080)
    s = " ".join(cmd)
    assert cmd[0].endswith("llama-server.exe")
    assert "-ot X=CPU" in s
    assert "-ctk q8_0 -ctv q8_0" in s
    assert "--port 8080" in s
    assert "-md" not in cmd


def test_cmd_no_override_when_fits():
    cmd = build_server_cmd(r"C:\llama", FakeModel(), plan(None),
                           PROFILES["coding"]["sampler"], 8080)
    assert "-ot" not in cmd


def test_cmd_moe_uses_n_cpu_moe():
    cmd = build_server_cmd(r"C:\llama", FakeModel(),
                           plan(None, n_cpu_moe=40, is_moe=True),
                           PROFILES["coding"]["sampler"], 8080)
    s = " ".join(cmd)
    assert "--n-cpu-moe 40" in s
    assert "-ot" not in cmd


def test_cmd_with_draft_uses_calibrated_speculative_optimum():
    cmd = build_server_cmd(r"C:\llama", FakeModel(), plan("X=CPU"),
                           PROFILES["chat"]["sampler"], 8080, draft=FakeDraft())
    s = " ".join(cmd)
    assert "--spec-type draft-simple" in s
    assert "--spec-draft-n-max 2" in s
    assert "-ngld 99" in s


def test_chat_profile_has_qwen_recommended_samplers():
    s = " ".join(PROFILES["chat"]["sampler"])
    assert "--temp 0.6" in s and "--presence-penalty 1.5" in s


class FakeMtpModel:
    path = r"D:\m\target-mtp.gguf"
    has_mtp = True


def test_mtp_disabled_by_default():
    """MTP is a regression on this hardware — disabled unless --mtp is passed."""
    cmd = build_server_cmd(r"C:\llama", FakeMtpModel(), plan("X=CPU"),
                           PROFILES["coding"]["sampler"], 8080)
    s = " ".join(cmd)
    assert "draft-mtp" not in s


def test_mtp_enabled_with_flag():
    """MTP can be explicitly enabled via enable_mtp=True."""
    cmd = build_server_cmd(r"C:\llama", FakeMtpModel(), plan("X=CPU"),
                           PROFILES["coding"]["sampler"], 8080,
                           enable_mtp=True)
    s = " ".join(cmd)
    assert "--spec-type draft-mtp" in s
    assert "--spec-draft-n-max 2" in s and "-ctxcp 2" in s


def test_mtp_n_max_override():
    cmd = build_server_cmd(r"C:\llama", FakeMtpModel(), plan("X=CPU"),
                           PROFILES["coding"]["sampler"], 8080,
                           mtp_n_max=3, enable_mtp=True)
    assert "--spec-draft-n-max 3" in " ".join(cmd)


def test_mtp_disabled_in_batch_profile():
    cmd = build_server_cmd(r"C:\llama", FakeMtpModel(), plan("X=CPU"),
                           PROFILES["batch"]["sampler"], 8080,
                           n_parallel=PROFILES["batch"]["np"],
                           enable_mtp=True)
    s = " ".join(cmd)
    assert "draft-mtp" not in s
    assert "-np 2" in s


def test_cmd_kv_quant():
    cmd = build_server_cmd(r"C:\llama", FakeModel(), plan("X=CPU", kv_quant="q4_0"),
                           PROFILES["coding"]["sampler"], 8080)
    s = " ".join(cmd)
    assert "-ctk q4_0 -ctv q4_0" in s


def test_cmd_thinking_flags():
    cmd = build_server_cmd(r"C:\llama", FakeModel(), plan("X=CPU"),
                           PROFILES["coding"]["sampler"], 8080,
                           reasoning="on", reasoning_format="deepseek",
                           reasoning_budget=500)
    s = " ".join(cmd)
    assert "--reasoning on" in s
    assert "--reasoning-format deepseek" in s
    assert "--reasoning-budget 500" in s


def test_cmd_thinking_off():
    cmd = build_server_cmd(r"C:\llama", FakeModel(), plan("X=CPU"),
                           PROFILES["fast"]["sampler"], 8080,
                           reasoning="off", reasoning_format="none")
    s = " ".join(cmd)
    assert "--reasoning off" in s
    assert "--reasoning-format none" in s


def test_cmd_single_slot_has_max_speed_flags():
    cmd = build_server_cmd(r"C:\llama", FakeModel(), plan(None),
                           PROFILES["coding"]["sampler"], 8080, n_parallel=1)
    s = " ".join(cmd)
    assert "--poll 100" in s
    assert "--cache-prompt" in s
    assert "-sps 0.0" in s


def test_mtp_skipped_for_pq2_0():
    class FakePq2Mtp:
        path = r"D:\m\bonsai-2.5-PQ2_0-mtp.gguf"
        has_mtp = True
        quant = "PQ2_0"

    cmd = build_server_cmd(r"C:\llama", FakePq2Mtp(), plan(None),
                           PROFILES["coding"]["sampler"], 8080,
                           enable_mtp=True)
    assert "draft-mtp" not in " ".join(cmd)


def test_wait_health_fails_fast_when_process_exited():
    class DeadProc:
        def poll(self):
            return 1

    assert kaskad_run.wait_health(19999, timeout_s=60, proc=DeadProc()) is False




