#!/usr/bin/env python3
"""Тесты модели tree vs chain. Чистая арифметика: ни GPU, ни модели, ни файлов.

Зачем тесты на симулятор: симулятор принимает РЕШЕНИЕ о том, что строить.
Если его формулы поедут, решение будет обоснованным только на вид. Здесь
зафиксированы: геометрия форм, формула ожидания, восстановление hit-кривой,
точка compute/bandwidth, якорь к замеренному чемпиону и — главное — оба
режима (когда дерево проигрывает и когда выигрывает), чтобы инструмент не
мог «доказать» заранее заготовленный вывод.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from tree_spec_sim import (  # noqa: E402
    ANCHOR_TPS,
    MAC_S_DEFAULT,
    MACS_PER_POS_GMAC,
    Shape,
    build_report,
    candidate_shapes,
    crossover_positions,
    expected_tokens,
    hit_curve_from_p,
    hit_for,
    parse_hit_curve,
    run,
    verify_time_ms,
)


# --------------------------------------------------------------- геометрия

def test_chain_positions_is_depth_plus_one():
    assert Shape("chain", 0).positions == 1
    assert Shape("chain", 2).positions == 3
    assert Shape("chain", 6).positions == 7


def test_tree_positions_are_geometric():
    assert Shape("tree", 1, 2).positions == 3      # 1 + 2
    assert Shape("tree", 1, 3).positions == 4      # 1 + 3
    assert Shape("tree", 2, 2).positions == 7      # 1 + 2 + 4
    assert Shape("tree", 3, 2).positions == 15     # 1 + 2 + 4 + 8


def test_breadth_one_is_a_chain():
    assert Shape("tree", 3, 1).positions == Shape("chain", 3).positions


# ------------------------------------------------------------ ожидание E

def test_expected_tokens_all_accepted():
    """Если драфтер всегда прав на всю глубину — токенов ровно 1 + глубина."""
    curve = {1: 1.0}
    assert expected_tokens(Shape("chain", 3), curve) == pytest.approx(4.0)


def test_expected_tokens_never_below_one():
    """Даже при нулевом попадании цель выдаёт один токен за пасс."""
    assert expected_tokens(Shape("chain", 6), {1: 0.0}) == pytest.approx(1.0)


def test_expected_tokens_matches_geometric_formula():
    curve = {1: 0.866}
    want = 1 + 0.866 + 0.866 ** 2
    assert expected_tokens(Shape("chain", 2), curve) == pytest.approx(want)


def test_expected_tokens_monotone_in_depth():
    curve = {1: 0.85}
    vals = [expected_tokens(Shape("chain", d), curve) for d in range(0, 7)]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_breadth_raises_hit_probability():
    """h(2) >= h(1): более широкое предложение не может попадать хуже."""
    curve = hit_curve_from_p(0.8)
    assert hit_for(curve, 2) >= hit_for(curve, 1)
    assert hit_for(curve, 4) >= hit_for(curve, 2)


# ------------------------------------------------------- hit-кривая

def test_zipf_curve_reproduces_top1():
    for p in (0.5, 0.7, 0.8, 0.9):
        curve = hit_curve_from_p(p)
        assert curve[1] == pytest.approx(p, abs=0.01)


def test_zipf_curve_is_monotone_and_bounded():
    curve = hit_curve_from_p(0.8)
    ks = sorted(curve)
    assert all(curve[k] <= 1.0 for k in ks)
    assert all(curve[b] >= curve[a] for a, b in zip(ks, ks[1:]))


def test_zipf_rejects_impossible_input():
    with pytest.raises(ValueError):
        hit_curve_from_p(1.0)
    with pytest.raises(ValueError):
        hit_curve_from_p(0.0)


def test_parse_hit_curve_interpolates():
    c = parse_hit_curve("1:0.80,2:0.90,4:0.96")
    assert c[1] == pytest.approx(0.80)
    assert c[2] == pytest.approx(0.90)
    assert c[3] == pytest.approx(0.93)   # середина между 2 и 4
    assert c[4] == pytest.approx(0.96)


def test_parse_hit_curve_requires_top1():
    with pytest.raises(ValueError):
        parse_hit_curve("2:0.9,4:0.95")


# --------------------------------------------- полоса vs вычисления

def test_crossover_matches_measured_optimum():
    """Главная валидация модели: при MAC_S=381 compute догоняет полосу на n≈3.

    Замеренный оптимум n_max=2 даёт ровно 3 позиции в батче (1 + 2 драфта).
    Если этот тест поедет, значит параметры модели разошлись с реальностью
    и симулятору больше нельзя верить.
    """
    n = crossover_positions(MAC_S_DEFAULT)
    assert 2.4 < n < 3.2, f"crossover={n:.2f} — не совпадает с замеренным n_max=2"


def test_crossover_scales_linearly_with_mac_s():
    base = crossover_positions(381.0)
    assert crossover_positions(762.0) == pytest.approx(2 * base, rel=0.01)
    assert crossover_positions(1905.0) == pytest.approx(5 * base, rel=0.01)


def test_verify_time_is_bandwidth_bound_at_small_n():
    """Одна позиция: время определяется чтением весов, а не вычислениями."""
    t1 = verify_time_ms(1, 381.0)
    t2 = verify_time_ms(2, 381.0)
    assert t1 == pytest.approx(t2, rel=0.15)


def test_verify_time_is_compute_bound_at_large_n():
    """Много позиций: время растёт линейно по числу позиций."""
    t10 = verify_time_ms(10, 381.0)
    t20 = verify_time_ms(20, 381.0)
    assert t20 > 1.7 * t10


def test_verify_time_monotone_in_positions():
    vals = [verify_time_ms(n, 381.0) for n in range(1, 33)]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_more_mac_s_is_never_slower():
    for n in (1, 3, 7, 15, 31):
        assert verify_time_ms(n, 1900.0) <= verify_time_ms(n, 381.0) + 1e-9


# --------------------------------------------------------------- якорь

def test_anchor_reproduces_measured_champion():
    """Смещение подобрано так, что модель точно воспроизводит замеренный 13.3 ток/с."""
    curve = hit_curve_from_p(0.866)
    anchor = Shape("chain", 2)
    tokens = expected_tokens(anchor, curve)
    offset = tokens / ANCHOR_TPS * 1000.0 - (11.0 + verify_time_ms(anchor.positions, 381.0))
    rep = build_report(anchor, curve, 381.0, 11.0, offset)
    assert rep["tps"] == pytest.approx(ANCHOR_TPS, rel=0.01)


# ------------------------------------- два режима: дерево проигрывает/выигрывает

def test_chain_dominates_tree_with_strong_drafter():
    """Текущий режим: драфтер силён на top-1.

    Глубина дешевле ширины: каждая позиция глубины добавляет ~h к ожиданию,
    а каждая ступень ширины удваивает число позиций ради прироста h1->h2.
    Поэтому при h1=0.866 дерево на этой машине проигрывает — и это НЕ баг модели.
    """
    curve = hit_curve_from_p(0.866)
    rep = run(MAC_S_DEFAULT, curve, 11.0, anchor_offset=0.0)
    best_chain = max((r["tps"] for r in rep.rows if r["kind"] == "chain"), default=0)
    best_tree = max((r["tps"] for r in rep.rows if r["kind"] == "tree"), default=0)
    assert best_chain > best_tree, "при сильном top-1 цепочка обязана выигрывать"


def test_tree_wins_when_top1_is_weak_but_top2_is_strong():
    """Обратный режим: токен цели редко первый, но почти всегда в первых двух.

    Симулятор обязан уметь показать выигрыш дерева — иначе он не инструмент,
    а доказательство заранее заготовленного вывода.
    """
    curve = {1: 0.45, 2: 0.98, 4: 0.995}
    rep = run(MAC_S_DEFAULT, curve, 11.0, anchor_offset=0.0)
    best_chain = max(r["tps"] for r in rep.rows if r["kind"] == "chain")
    best_tree = max(r["tps"] for r in rep.rows if r["kind"] == "tree")
    assert best_tree > best_chain, "при провале top-1 и сильном top-2 дерево обязано выигрывать"


def test_chain_still_wins_at_high_mac_s_when_bandwidth_bound():
    """Если вычисления станут дешёвыми, выигрывает не ширина, а ГЛУБИНА.

    При MAC_S=2600 полосовой член доминирует, позиции почти бесплатны —
    и тогда максимум даёт самая длинная цепочка, а не дерево.
    Это ключевой вывод: рычаг — не форма, а сколько позиций влезает.
    """
    curve = hit_curve_from_p(0.866)
    rep = run(2600.0, curve, 11.0, anchor_offset=0.0)
    best_chain = max(r["tps"] for r in rep.rows if r["kind"] == "chain")
    best_tree = max(r["tps"] for r in rep.rows if r["kind"] == "tree")
    assert best_chain > best_tree


# ------------------------------------------------------------- CLI smoke

def test_cli_json_runs_and_is_wellformed():
    """Симулятор не трогает GPU и файлы — можно безопасно вызывать в тестах."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "tree_spec_sim.py"), "--json"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["rows"], "нет строк в отчёте"
    assert "macs_per_pos_gmac" in data["model"]
    assert data["crossover_positions"] > 0
    # все формы должны быть посчитаны, а не выброшены
    assert len(data["rows"]) == len(candidate_shapes())


def test_cli_sweep_runs():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "tree_spec_sim.py"), "--sweep"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert "КАРТА РЕШЕНИЙ" in r.stdout
