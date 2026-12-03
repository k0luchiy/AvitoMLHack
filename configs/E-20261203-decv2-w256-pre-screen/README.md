---
id: E-20261203-decv2-w256-pre-screen
hypothesis: H-081     # from HYPOTHESES.md
status: done
owner: k0luchiy
created: 2026-12-03
baseline: E-20261203-decv2-w192-pre-screen
decision: accepted
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37910        # written by tools/train.py
delta: 0.00060           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00076, 0.00197] # written by tools/train.py
---

# E-20261203-decv2-w256-pre-screen

## Гипотеза

H‑081. Проверяем, улучшает ли ширина 256 контентный бэкбон Decoupled v2.

## Что меняется

Тот же протокол и 512 train-шардов, что у `E-20261203-decv2-w192-pre-screen`. Ширина 256, восемь голов. Имя задания Slurm `decv2-w256-pre-screen`, ориентир 3 ч на A100.

## Критерий успеха

Среди прогонов с NDCG на `history=0` ≥ 0.368 выбираем максимальный полный val NDCG. Победителя продолжаем до 50 000 шагов по протоколу [w192](../E-20261203-decv2-w192-pre-screen/README.md).

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-03T05:06:39, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261203-decv2-w256-pre-screen`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37910** |
| val NDCG@10 | 0.25520 |
| val NDCG@30 | 0.32275 |
| лучший шаг | 25000 |
| train: лент / строк | 3,156,748 / 247,535,048 |
| признаков | 12 |
| время обучения, с | 4561 |
| Δ к `E-20261203-decv2-w192-pre-screen` (95% CI) | +0.00060 [-0.00076, +0.00197] |

Срезы val NDCG:

- feed_size: 5-20: 0.5832 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4175 (3286), recall@30 0.964, miss@30 161, 51-100: 0.3373 (3138), recall@30 0.701, miss@30 1448, 101-300: 0.2764 (5306), recall@30 0.400, miss@30 6220
- history: 0: 0.3695 (194), recall@30 0.684, miss@30 79, 1-63: 0.3935 (1760), recall@30 0.732, miss@30 700, 64-255: 0.3814 (8293), recall@30 0.704, miss@30 4677, 256: 0.3690 (4176), recall@30 0.700, miss@30 2373
- n_pos_bin: 1: 0.3737 (10742), recall@30 0.747, miss@30 2713, 2: 0.3771 (2217), recall@30 0.632, miss@30 1631, 3: 0.3935 (726), recall@30 0.547, miss@30 986, 4+: 0.4497 (738), recall@30 0.479, miss@30 2499
<!-- results:end -->

## Выводы и решение

Завершено: **0.37910** @25k, Δ к w192 **+0.00060** [−0.00076, +0.00197]; `history=0` = **0.3695**
(порог 0.368 пройден). Победитель скрининга: продолжаем до 50k отдельным `E-20261203-decv2-pre`
(resume_from `step_000025000.pt`). Оба варианта немного ниже `solo-pre-fast256` по агрегату
(0.37956), но у decv2 сильно лучше `history=0` (0.3695 против 0.3553) — это его заявленная сила.
Время 1.27 ч.
