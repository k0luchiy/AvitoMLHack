---
id: E-20261125-mono-raw
hypothesis: H-058     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-25
baseline: E-20261114-nn-history
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36344        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261125-mono-raw

## Гипотеза

Измеряем качество моно-трансформера с отдельными токенами событий истории. Общее описание в `HYPOTHESES.md` (H-058).

## Что меняется

Трансформер принимает токены пользователя, событий истории и кандидатов. Обучаем на полных лентах с seed 42 и бюджетом 5 000 шагов. На полном val считаем NDCG по последним весам EMA с FP32-инференсом.

## Критерий успеха

Получить конечные скоры для всех кандидатов val и зафиксировать контроль для эксперимента с памятью. Сравнение с исходной NN служит ориентиром, поскольку бюджеты обучения различаются.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-27T08:29:07, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261125-mono-raw`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36344** |
| val NDCG@10 | 0.23443 |
| val NDCG@30 | 0.30338 |
| лучший шаг | 5000 |
| train: лент / строк | 79,896 / 6,282,067 |
| признаков | 12 |
| время обучения, с | 300 |

Срезы val NDCG:

- feed_size: 5-20: 0.5683 (2693), recall@30 1.000, miss@30 0, 21-50: 0.3990 (3286), recall@30 0.958, miss@30 186, 51-100: 0.3195 (3138), recall@30 0.671, miss@30 1546, 101-300: 0.2635 (5306), recall@30 0.362, miss@30 6553
- history: 0: 0.3584 (194), recall@30 0.686, miss@30 79, 1-63: 0.3723 (1760), recall@30 0.708, miss@30 754, 64-255: 0.3676 (8293), recall@30 0.685, miss@30 4898, 256: 0.3516 (4176), recall@30 0.672, miss@30 2554
- n_pos_bin: 1: 0.3592 (10742), recall@30 0.725, miss@30 2954, 2: 0.3575 (2217), recall@30 0.615, miss@30 1707, 3: 0.3704 (726), recall@30 0.518, miss@30 1050, 4+: 0.4368 (738), recall@30 0.461, miss@30 2574
<!-- results:end -->

## Выводы и решение

5k-результат **бюджетно ограничен**: лучший шаг — последний (5000). Solo **0.36344** (baseline `E-20261114-nn-history` 0.36217;
его `val_pred` нет, поэтому CI не считается). Фиксированная смесь 4×GBDT + mono
(0.8×`blend-top3` + 0.2×mono, z-скоры) даёт **0.37800**, Δ **−0.00155**
[−0.00248, −0.00069] — хуже базы. `blend-top3` использован вместо `blend-covis`,
потому что у последнего нет `val_pred`; вывод от этого не меняется.

Solo ниже порога 0.375, смесь ухудшает NDCG → `inconclusive`; запущен 10k-контроль.
