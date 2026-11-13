---
id: E-20261113-blend-item-stats-seeds
hypothesis: H-018     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: inconclusive     # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37281        # written by tools/train.py
delta: 0.00128           # written by tools/train.py (vs baseline)
delta_ci95: [7e-05, 0.00266] # written by tools/train.py
---

# E-20261113-blend-item-stats-seeds

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Вариант (б): усреднение одной и той же модели по seed (item-stats, seed 42 и 7).

## Что меняется

Ничего не обучается: среднее z-скоров внутри ленты `E-20261113-lgb-item-stats` и `E-20261113-lgb-item-stats-s2`, равные веса.

## Критерий успеха

Принимаем, если Δ к item-stats (seed 42) ≥ +0.0015 и нижняя граница 95% CI > 0 (порог из H-018). Иначе
inconclusive; Δ < 0 с CI ниже 0 — rejected.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-13T23:34:51, commit `0171c4e`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261113-blend-item-stats-seeds`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37281** |
| val NDCG@10 | 0.24706 |
| val NDCG@30 | 0.31508 |
| участники смеси (веса) | `E-20261113-lgb-item-stats` (0.5), `E-20261113-lgb-item-stats-s2` (0.5) |
| Δ к `E-20261113-lgb-item-stats` (95% CI) | +0.00128 [+0.00007, +0.00266] |

Срезы val NDCG:

- feed_size: 5-20: 0.5694 (2693), 21-50: 0.4131 (3286), 51-100: 0.3328 (3138), 101-300: 0.2718 (5306)
- history: 0: 0.3809 (194), 1-63: 0.3896 (1760), 64-255: 0.3746 (8293), 256: 0.3618 (4176)
<!-- results:end -->

## Выводы и решение

- Усреднение item-stats по двум seed: val NDCG **0.37281**, Δ к item-stats seed 42 **+0.00128** [+0.00007, +0.00266] —
  CI выше 0, но порог +0.0015 не достигнут → **inconclusive**.
- Усреднение seed даёт примерно столько же, сколько пара item-stats + more-feeds (+0.0015), и меньше, чем добавка модели
  с другой функцией потерь (смесь из трёх: +0.0027). Разнообразие схем обучения ценнее числа seed.
- Для финального сабмита seed-усреднение каждого участника смеси — дешёвая добавка ~+0.001; приоритет ниже новых
  классов моделей (H-006).
