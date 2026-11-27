"""
Unit and integration tests for SymbolicAssistant (Physics-CDCL Neuro-Symbolic Engine).
"""

import pytest
from src.kaskad_cdcl.symbolic_assistant import (
    SymbolicAssistant,
    ConstraintProblem,
    get_symbolic_assistant,
)
from src.kaskad_cdcl.solver_bridge import CDCLBridge


def test_symbolic_assistant_basic_sat():
    assistant = get_symbolic_assistant()

    # 3 houses problem:
    # 3 people: architect, mathematician, physicist
    # 3 houses: house1, house2, house3
    # Constraints:
    # - physicist in house1
    # - architect != house1
    # - mathematician > physicist (mathematician to the right of physicist)
    # - architect == house3
    problem = ConstraintProblem(
        items=["physicist", "architect", "mathematician"],
        slots=["house1", "house2", "house3"],
        constraints=[
            "physicist == house1",
            "architect != house1",
            "mathematician > physicist",
            "architect == house3",
        ],
    )

    res = assistant.solve_assignment(problem)

    assert res.success is True
    assert res.status == "SAT"
    assert res.solution is not None
    assert res.solution["physicist"] == "house1"
    assert res.solution["architect"] == "house3"
    assert res.solution["mathematician"] == "house2"
    # Physics-CDCL microsecond performance check
    assert res.solver_time_us < 5000  # Less than 5 ms (usually ~20-50 us)
    assert res.total_time_ms < 50.0   # End-to-end python compilation + C++ solve < 50ms


def test_symbolic_assistant_unsat_contradiction():
    assistant = get_symbolic_assistant()

    # Contradictory problem:
    # A == house1, B == house1, but only 1 person per house allowed
    problem = ConstraintProblem(
        items=["alice", "bob"],
        slots=["house1", "house2"],
        constraints=[
            "alice == house1",
            "bob == house1",
        ],
    )

    res = assistant.solve_assignment(problem)

    assert res.success is False
    assert res.status == "UNSAT"
    assert res.solution is None


def test_symbolic_assistant_ordering_constraints():
    assistant = get_symbolic_assistant()

    # 4 items in ordered queue: A < B < C < D
    problem = ConstraintProblem(
        items=["a", "b", "c", "d"],
        slots=["slot1", "slot2", "slot3", "slot4"],
        constraints=[
            "a < b",
            "b < c",
            "c < d",
        ],
    )

    res = assistant.solve_assignment(problem)

    assert res.success is True
    assert res.status == "SAT"
    assert res.solution["a"] == "slot1"
    assert res.solution["b"] == "slot2"
    assert res.solution["c"] == "slot3"
    assert res.solution["d"] == "slot4"


def test_symbolic_assistant_size_mismatch():
    assistant = get_symbolic_assistant()

    problem = ConstraintProblem(
        items=["a", "b"],
        slots=["slot1", "slot2", "slot3"],
    )
    res = assistant.solve_assignment(problem)
    assert res.success is False
    assert res.status == "ERROR"


def test_symbolic_assistant_solve_from_llm_json():
    assistant = get_symbolic_assistant()

    # Emulate typical LLM response with Markdown and JSON
    llm_output = '''
Вот формализация задачи в виде системы ограничений:
```json
{
  "items": ["архитектор", "математик", "физик"],
  "slots": ["красный", "синий", "зеленый"],
  "constraints": [
    "математик != зеленый",
    "архитектор справа от математика",
    "физик != красный",
    "математик == красный"
  ]
}
```
Готово к запуску в SAT решателе.
'''
    res = assistant.solve_from_llm(llm_output)

    assert res.success is True
    assert res.status == "SAT"
    assert res.solution is not None
    # математик в красном
    assert res.solution["математик"] == "красный"
    # архитектор справа от математика (синий или зеленый)
    # физик не в красном
    assert res.solver_time_us < 2000


def test_symbolic_assistant_solve_plan_architecture_path():
    assistant = get_symbolic_assistant()

    steps = [
        "миграция бд",
        "брокер редис",
        "middleware сокетов",
        "api эндпоинт",
        "интеграционные тесты",
    ]

    constraints = [
        "middleware сокетов требует миграция бд",
        "api эндпоинт требует middleware сокетов",
        "api эндпоинт требует брокер редис",
        "интеграционные тесты после api эндпоинт",
        "миграция бд в начале",
    ]

    res = assistant.solve_plan(steps, constraints)

    assert res.success is True
    assert res.status == "SAT"
    assert res.solution is not None
    assert res.solution["миграция бд"] == "шаг 1"
    assert res.solution["интеграционные тесты"] == "шаг 5"
    assert res.solver_time_us < 2000  # Microsecond solve time!


def test_symbolic_assistant_solve_plan_deadlock_detection():
    assistant = get_symbolic_assistant()

    # Circular dependency deadlock: A requires B and B requires A
    steps = ["модуль auth", "модуль session"]
    constraints = [
        "модуль auth требует модуль session",
        "модуль session требует модуль auth",
    ]

    res = assistant.solve_plan(steps, constraints)

    assert res.success is False
    assert res.status == "UNSAT"
    assert res.solution is None

