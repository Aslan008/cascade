#!/usr/bin/env python3
"""
SurgeSpec Simulator — моделирование конвейерной спекуляции
с опережающим фантомным драфтом.

Цель: валидировать математическую модель SurgeSpec на реальных
параметрах нашего оборудования и замеренных acceptance rates.
"""
import json
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# ============================================================================
# Параметры оборудования (замеренные на RTX 4060 Laptop + i7-13650HX)
# ============================================================================
T_GPU_VERIFY_1TOK_MS = 35.0    # GPU: время декодирования 1 токена (bandwidth-bound)
T_GPU_VERIFY_BATCH_OVERHEAD_MS = 2.0  # Дополнительная задержка батчевой верификации
T_CPU_DRAFT_MS = 11.0          # CPU: время одного прохода DSpark драфтера (14 потоков)
T_SYNC_MS = 2.0                # Синхронизация (подготовка батча, сигналы)
T_ROLLBACK_MS = 1.5            # Откат KV-кэша драфтера

# ============================================================================
# Конфигурации для симуляции
# ============================================================================
@dataclass
class SpecConfig:
    """Параметры спекулятивной конфигурации."""
    name: str
    n_max: int                  # Максимальное окно спекуляции
    p_accept: float             # Вероятность принятия одного токена
    enable_surge: bool = False  # Включить SurgeSpec (фантомный драфт)
    enable_adaptive: bool = False  # Включить AdaptiveWindow
    adaptive_thresholds: tuple = (0.60, 0.90)  # EMA пороги (low, high)

@dataclass
class SimStats:
    """Статистика симуляции."""
    total_tokens: int = 0
    total_time_ms: float = 0.0
    total_cycles: int = 0
    gpu_active_ms: float = 0.0
    gpu_idle_ms: float = 0.0
    phantom_hits: int = 0        # Фантом оказался валиден
    phantom_misses: int = 0      # Фантом отброшен
    phantom_skipped: int = 0     # Фантом не запускался (низкий EMA)
    rollbacks: int = 0
    n_max_history: List[int] = field(default_factory=list)

    @property
    def throughput(self):
        return self.total_tokens / (self.total_time_ms / 1000.0) if self.total_time_ms > 0 else 0

    @property
    def gpu_utilization(self):
        total = self.gpu_active_ms + self.gpu_idle_ms
        return self.gpu_active_ms / total if total > 0 else 0

    @property
    def phantom_hit_rate(self):
        total = self.phantom_hits + self.phantom_misses
        return self.phantom_hits / total if total > 0 else 0


def gpu_verify_time(n_tokens_in_batch: int) -> float:
    """Время GPU верификации батча из n токенов."""
    # Батч верификация немного дольше из-за KV fill и attention over more positions
    # Но не линейно — GPU параллелизм это сглаживает
    return T_GPU_VERIFY_1TOK_MS + T_GPU_VERIFY_BATCH_OVERHEAD_MS * (n_tokens_in_batch - 1)


def simulate_acceptance(n_max: int, p_accept: float) -> int:
    """Симулирует драфт из n_max токенов, возвращает число принятых (0..n_max)."""
    accepted = 0
    for _ in range(n_max):
        if random.random() < p_accept:
            accepted += 1
        else:
            break  # Цепочка прерывается при первом отклонении
    return accepted


def simulate_sequential(config: SpecConfig, n_tokens_target: int) -> SimStats:
    """Симулирует стандартное последовательное декодирование (текущий подход)."""
    stats = SimStats()
    
    while stats.total_tokens < n_tokens_target:
        n_max = config.n_max
        
        # Фаза 1: CPU драфт
        t_draft = T_CPU_DRAFT_MS
        
        # Фаза 2: Синхронизация → GPU
        t_sync1 = T_SYNC_MS
        
        # Фаза 3: GPU верификация
        n_batch = 1 + n_max  # sampled + draft tokens
        t_verify = gpu_verify_time(n_batch)
        
        # Фаза 4: Синхронизация ← GPU
        t_sync2 = T_SYNC_MS
        
        # Определяем сколько токенов принято
        n_accepted = simulate_acceptance(n_max, config.p_accept)
        total_accepted = 1 + n_accepted  # sampled + accepted drafts
        
        # Учёт времени
        cycle_time = t_draft + t_sync1 + t_verify + t_sync2
        stats.total_time_ms += cycle_time
        stats.total_tokens += total_accepted
        stats.total_cycles += 1
        stats.gpu_active_ms += t_verify
        stats.gpu_idle_ms += (t_draft + t_sync1 + t_sync2)
        
        if n_accepted < n_max:
            stats.rollbacks += 1
    
    return stats


def simulate_surgespec(config: SpecConfig, n_tokens_target: int) -> SimStats:
    """Симулирует SurgeSpec — конвейерную спекуляцию с фантомным драфтом."""
    stats = SimStats()
    
    # Адаптивное окно: EMA acceptance rate
    ema_acceptance = config.p_accept  # Начальное значение
    ema_alpha = 0.15  # Коэффициент сглаживания
    
    # Состояние конвейера
    has_phantom_wave = False  # Есть ли готовый фантомный драфт
    is_first_cycle = True
    
    while stats.total_tokens < n_tokens_target:
        # Определить текущий n_max
        if config.enable_adaptive:
            low_th, high_th = config.adaptive_thresholds
            if ema_acceptance > high_th:
                current_n_max = min(config.n_max + 1, 4)  # Агрессивный
            elif ema_acceptance < low_th:
                current_n_max = max(config.n_max - 1, 1)  # Консервативный
            else:
                current_n_max = config.n_max
            stats.n_max_history.append(current_n_max)
        else:
            current_n_max = config.n_max
        
        n_batch = 1 + current_n_max
        t_verify = gpu_verify_time(n_batch)
        
        if is_first_cycle or not config.enable_surge:
            # Первый цикл или SurgeSpec выключен — обычная последовательность
            t_draft = T_CPU_DRAFT_MS
            t_cycle = t_draft + T_SYNC_MS + t_verify + T_SYNC_MS
            stats.gpu_idle_ms += (t_draft + T_SYNC_MS + T_SYNC_MS)
            is_first_cycle = False
        elif has_phantom_wave:
            # У нас есть фантомный драфт! Проверяем, валиден ли он
            n_accepted_prev = simulate_acceptance(current_n_max, config.p_accept)
            total_accepted_prev = 1 + n_accepted_prev
            
            if n_accepted_prev == current_n_max:
                # ПОЛНЫЙ УСПЕХ: все токены приняты → фантом валиден
                stats.phantom_hits += 1
                # GPU сразу начинает верификацию фантомного батча — 0 простоя!
                t_cycle = t_verify  # Только время верификации
                stats.gpu_idle_ms += 0  # GPU не простаивает
                stats.total_tokens += total_accepted_prev
                stats.total_cycles += 1
                stats.gpu_active_ms += t_verify
                
                # Обновить EMA
                step_rate = n_accepted_prev / current_n_max
                ema_acceptance = ema_alpha * step_rate + (1 - ema_alpha) * ema_acceptance
                
                # Пока GPU верифицирует этот фантом, CPU уже готовит следующий
                # (учитывается в следующей итерации)
                has_phantom_wave = True  # CPU успевает подготовить за время t_verify
                
                stats.total_time_ms += t_cycle
                continue  # Переходим к следующему циклу
            else:
                # ПРОМАХ: нужен откат + ре-драфт
                stats.phantom_misses += 1
                stats.rollbacks += 1
                stats.total_tokens += total_accepted_prev
                stats.total_cycles += 1
                stats.gpu_active_ms += t_verify
                
                # GPU верификация + откат KV кэша + ре-драфт + синхр.
                t_cycle = t_verify + T_ROLLBACK_MS + T_CPU_DRAFT_MS + T_SYNC_MS
                stats.gpu_idle_ms += (T_ROLLBACK_MS + T_CPU_DRAFT_MS + T_SYNC_MS)
                
                step_rate = n_accepted_prev / current_n_max
                ema_acceptance = ema_alpha * step_rate + (1 - ema_alpha) * ema_acceptance
                
                has_phantom_wave = False
                stats.total_time_ms += t_cycle
                continue
        else:
            # Нет фантома: обычный цикл с проверкой, стоит ли запускать фантом
            t_draft = T_CPU_DRAFT_MS
            t_cycle = t_draft + T_SYNC_MS + t_verify + T_SYNC_MS
            stats.gpu_idle_ms += (t_draft + T_SYNC_MS + T_SYNC_MS)
        
        # Симуляция принятия токенов для текущего (не-фантомного) шага
        n_accepted = simulate_acceptance(current_n_max, config.p_accept)
        total_accepted = 1 + n_accepted
        
        stats.total_tokens += total_accepted
        stats.total_cycles += 1
        stats.gpu_active_ms += t_verify
        stats.total_time_ms += t_cycle
        
        if n_accepted < current_n_max:
            stats.rollbacks += 1
        
        # Обновить EMA
        step_rate = n_accepted / current_n_max if current_n_max > 0 else 0
        ema_acceptance = ema_alpha * step_rate + (1 - ema_alpha) * ema_acceptance
        
        # Решить, запускать ли фантомный драфт
        if config.enable_surge:
            should_phantom = ema_acceptance >= config.adaptive_thresholds[0] if config.enable_adaptive else True
            if should_phantom and T_CPU_DRAFT_MS < t_verify:
                # CPU успевает подготовить фантом пока GPU верифицирует
                has_phantom_wave = True
            else:
                has_phantom_wave = False
                if config.enable_surge:
                    stats.phantom_skipped += 1
    
    return stats


def run_simulation_suite():
    """Запускает полный набор симуляций для разных конфигураций."""
    
    N_TOKENS = 1000
    N_RUNS = 50  # Повторений для усреднения стохастики
    
    configs = [
        # Baseline
        SpecConfig("Pure GPU (no spec)", n_max=0, p_accept=0.0),
        
        # Текущий чемпион
        SpecConfig("Sequential DSpark (n_max=2, p=0.85)", n_max=2, p_accept=0.85),
        SpecConfig("Sequential DSpark (n_max=2, p=0.80)", n_max=2, p_accept=0.80),
        SpecConfig("Sequential DSpark (n_max=2, p=0.90)", n_max=2, p_accept=0.90),
        
        # SurgeSpec
        SpecConfig("SurgeSpec (n_max=2, p=0.85)", n_max=2, p_accept=0.85, enable_surge=True),
        SpecConfig("SurgeSpec (n_max=2, p=0.80)", n_max=2, p_accept=0.80, enable_surge=True),
        SpecConfig("SurgeSpec (n_max=2, p=0.90)", n_max=2, p_accept=0.90, enable_surge=True),
        
        # SurgeSpec + AdaptiveWindow
        SpecConfig("SurgeSpec+Adaptive (n_max=2, p=0.85)", n_max=2, p_accept=0.85, 
                   enable_surge=True, enable_adaptive=True),
        SpecConfig("SurgeSpec+Adaptive (n_max=2, p=0.90)", n_max=2, p_accept=0.90, 
                   enable_surge=True, enable_adaptive=True),
    ]
    
    print("=" * 100)
    print("SurgeSpec Simulator — Валидация математической модели")
    print("=" * 100)
    print(f"Параметры оборудования:")
    print(f"  GPU verify (1 tok): {T_GPU_VERIFY_1TOK_MS} ms")
    print(f"  GPU batch overhead: {T_GPU_VERIFY_BATCH_OVERHEAD_MS} ms/extra_tok")
    print(f"  CPU draft time:     {T_CPU_DRAFT_MS} ms")
    print(f"  Sync overhead:      {T_SYNC_MS} ms")
    print(f"  KV rollback:        {T_ROLLBACK_MS} ms")
    print(f"  Target tokens:      {N_TOKENS} (averaged over {N_RUNS} runs)")
    print("=" * 100)
    
    results = []
    
    for config in configs:
        run_stats = []
        for _ in range(N_RUNS):
            random.seed(None)
            if config.n_max == 0:
                # Pure GPU: один токен за цикл
                stats = SimStats()
                for _ in range(N_TOKENS):
                    t = T_GPU_VERIFY_1TOK_MS
                    stats.total_time_ms += t
                    stats.total_tokens += 1
                    stats.total_cycles += 1
                    stats.gpu_active_ms += t
                run_stats.append(stats)
            elif config.enable_surge:
                run_stats.append(simulate_surgespec(config, N_TOKENS))
            else:
                run_stats.append(simulate_sequential(config, N_TOKENS))
        
        # Усреднение
        avg_tps = statistics.mean(s.throughput for s in run_stats)
        avg_util = statistics.mean(s.gpu_utilization for s in run_stats)
        avg_phantom_hit = statistics.mean(s.phantom_hit_rate for s in run_stats) if config.enable_surge else 0
        avg_cycles = statistics.mean(s.total_cycles for s in run_stats)
        avg_toks_per_cycle = statistics.mean(s.total_tokens / s.total_cycles for s in run_stats)
        
        std_tps = statistics.stdev(s.throughput for s in run_stats) if N_RUNS > 1 else 0
        
        results.append({
            "name": config.name,
            "avg_tps": round(avg_tps, 2),
            "std_tps": round(std_tps, 2),
            "gpu_util": round(avg_util * 100, 1),
            "phantom_hit_rate": round(avg_phantom_hit * 100, 1),
            "avg_cycles": round(avg_cycles, 1),
            "avg_toks_per_cycle": round(avg_toks_per_cycle, 2),
            "surge": config.enable_surge,
            "adaptive": config.enable_adaptive,
        })
    
    # Печать таблицы результатов
    print(f"\n{'Конфигурация':<45} | {'tok/s':>7} {'±':>3} | {'GPU%':>5} | {'Phantom%':>8} | {'tok/cyc':>7}")
    print("-" * 100)
    
    baseline_tps = results[0]["avg_tps"]
    champion_tps = results[1]["avg_tps"]
    
    for r in results:
        pct_vs_gpu = ((r["avg_tps"] / baseline_tps) - 1) * 100 if baseline_tps > 0 else 0
        pct_vs_champ = ((r["avg_tps"] / champion_tps) - 1) * 100 if champion_tps > 0 else 0
        
        surge_marker = " ★" if r["surge"] else ""
        adaptive_marker = " ◆" if r["adaptive"] else ""
        
        print(f"{r['name']:<45} | {r['avg_tps']:>5.1f} {r['std_tps']:>4.1f} | {r['gpu_util']:>4.1f}% | "
              f"{r['phantom_hit_rate']:>6.1f}%  | {r['avg_toks_per_cycle']:>5.2f}"
              f"  (+{pct_vs_gpu:.0f}% GPU, +{pct_vs_champ:.0f}% champ){surge_marker}{adaptive_marker}")
    
    print("=" * 100)
    print("★ = SurgeSpec enabled, ◆ = AdaptiveWindow enabled")
    
    # Сохранить результаты
    out_path = Path(__file__).parent / "surgespec_sim_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nРезультаты сохранены: {out_path}")
    
    return results


if __name__ == "__main__":
    run_simulation_suite()
