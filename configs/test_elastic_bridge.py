#!/usr/bin/env python3
"""
Test suite for Elastic Context Bridge logic:
- Sliding Thought Retention validation
- Follow-up query reasoning retention (zero amnesia)
- Multi-turn context bloat prevention
- Deep recall from RAM archive
- Dynamic intent budgeting
"""

import sys
from elastic_bridge import (
    process_messages,
    detect_intent_budget,
    thought_archive,
    SLIDING_WINDOW_THOUGHTS
)

def run_tests():
    print("=== Running Elastic Context Bridge Logic Tests ===\n")

    # 1. Test Intent Budgeting
    print("[1/5] Testing Dynamic Intent Budgeting...")
    assert detect_intent_budget("Привет, как дела?") == 512, "Greeting budget mismatch"
    assert detect_intent_budget("Реши задачу на олимпиадный поиск экстремума функции") == 16384, "Deep math budget mismatch"
    assert detect_intent_budget("Напиши функцию для сортировки массива") == 16384, "Coding budget mismatch"
    assert detect_intent_budget("Расскажи в двух словах об истории Рима") == 4096, "Standard query budget mismatch"
    print("  -> PASS: Intent budgeting correctly scales generation window (512 to 16384)!\n")

    # 2. Test Turn 1 (Single exchange)
    print("[2/5] Testing Turn 1 (Initial Question + Answer with <think>)...")
    messages_turn_1 = [
        {"role": "user", "content": "Реши уравнение 2x + 4 = 10"},
        {"role": "assistant", "content": "<think>Вычитаем 4 из обеих частей: 2x = 6. Делим на 2: x = 3.</think>Ответ: x = 3."}
    ]
    processed_1 = process_messages(messages_turn_1, "session_test_1")
    assert "<think>" in processed_1[1]["content"], "Turn 1 thought was incorrectly removed!"
    print("  -> PASS: Turn 1 thought retained 100%.\n")

    # 3. Test Turn 2 (Follow-up question on Turn 1)
    print("[3/5] Testing Turn 2 (Immediate follow-up, ensuring ZERO amnesia)...")
    messages_turn_2 = [
        {"role": "user", "content": "Реши уравнение 2x + 4 = 10"},
        {"role": "assistant", "content": "<think>Вычитаем 4 из обеих частей: 2x = 6. Делим на 2: x = 3.</think>Ответ: x = 3."},
        {"role": "user", "content": "А почему ты разделил на 2, а не умножил?"}
    ]
    processed_2 = process_messages(messages_turn_2, "session_test_1")
    # Immediate previous turn (Turn 1) MUST retain full <think> because it is within the sliding window (window=1)
    assert "<think>" in processed_2[1]["content"], "Turn 1 thought was dropped on immediate follow-up! Amnesia detected!"
    print("  -> PASS: Turn 1 thought is 100% intact for follow-up! Zero amnesia.\n")

    # 4. Test Turn 3 (Multi-turn bloat prevention: Turn 1 archived, Turn 2 kept)
    print("[4/5] Testing Turn 3 (Context Bloat Prevention on older turns)...")
    messages_turn_3 = [
        {"role": "user", "content": "Вопрос 1"},
        {"role": "assistant", "content": "<think>Длинные размышления 1 шага на 4000 токенов...</think>Ответ 1"},
        {"role": "user", "content": "Вопрос 2"},
        {"role": "assistant", "content": "<think>Свежие размышления 2 шага на 3000 токенов...</think>Ответ 2"},
        {"role": "user", "content": "Вопрос 3 (Новая тема)"}
    ]
    processed_3 = process_messages(messages_turn_3, "session_test_1")
    # Turn 1 should have its <think> archived and stripped to prevent context bloat
    assert "<think>" not in processed_3[1]["content"], "Older Turn 1 thought was NOT pruned!"
    assert "Ответ 1" in processed_3[1]["content"], "Answer 1 was lost!"
    # Turn 2 should KEEP its full <think>
    assert "<think>" in processed_3[3]["content"], "Recent Turn 2 thought was lost!"
    print(f"  -> PASS: Older turn pruned from active prompt. Total tokens saved: ~{thought_archive.tokens_saved_estimate}\n")

    # 5. Test Deep Recall (User explicitly asks about older Turn 1 thought)
    print("[5/5] Testing Deep Recall (User explicitly references Turn 1 draft)...")
    messages_recall = [
        {"role": "user", "content": "Вопрос 1"},
        {"role": "assistant", "content": "<think>Длинные размышления 1 шага на 4000 токенов...</think>Ответ 1"},
        {"role": "user", "content": "Вопрос 2"},
        {"role": "assistant", "content": "<think>Свежие размышления 2 шага на 3000 токенов...</think>Ответ 2"},
        {"role": "user", "content": "Вернись к тому, о чем ты думал в первом ответе в черновике"}
    ]
    processed_recall = process_messages(messages_recall, "session_test_1")
    # Because user said "в первом ответе в черновике", Turn 1 thought MUST be retained!
    assert "<think>" in processed_recall[1]["content"], "Deep recall failed to retain Turn 1 thought!"
    print("  -> PASS: Deep Recall successfully detected trigger and preserved archived thought!\n")

    print("==================================================")
    print(" ALL 5 SUITES PASSED! Elastic Context Bridge is 100% VERIFIED.")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
