"""Doctor pure classifiers (no hardware)."""
from kaskad_doctor import (FAIL, OK, WARN, classify_cuda_variant, classify_disk,
                           classify_power, classify_power_plan, classify_vram)


def test_cuda_variant():
    assert classify_cuda_variant(["cudart64_12.dll", "cublas64_12.dll"])[0] == OK
    assert classify_cuda_variant(["cudart64_13.dll"])[0] == FAIL
    assert classify_cuda_variant([])[0] == WARN


def test_vram():
    assert classify_vram(60, 8188)[0] == OK
    assert classify_vram(600, 8188)[0] == WARN
    assert classify_vram(7000, 8188)[0] == FAIL


def test_power():
    assert classify_power(True)[0] == OK
    assert classify_power(False)[0] == FAIL
    assert classify_power(None)[0] == WARN


def test_power_plan():
    assert classify_power_plan("High performance")[0] == OK
    assert classify_power_plan("Высокая производительность")[0] == OK
    assert classify_power_plan("Balanced")[0] == WARN


def test_disk():
    assert classify_disk(120)[0] == OK
    assert classify_disk(5)[0] == WARN
    assert classify_disk(0.5)[0] == FAIL
