---
id: E-20261120-lgb-sizeweight-a10
hypothesis: H-048     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-20
baseline: E-20261116-lgb-item-stats-40
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36595        # written by tools/train.py
delta: -0.00108          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00357, 0.00115] # written by tools/train.py
---

# E-20261120-lgb-sizeweight-a10

## Гипотеза

H-048 — Мягкий upweight крупных лент (общее описание — в `HYPOTHESES.md`).

## Что меняется

`data.feed_weight="size_power"`, `alpha=1.0`: вес строки `(feed_size/median)^alpha`, clip [0.5, 1.5], среднее 1. В отличие от H-034, крупные ленты получают больше веса, а не все одинаково.

## Критерий успеха

Δ val NDCG ≥ **+0.001** к item-stats-40, нижняя граница 95% CI > 0. Дополнительно: не хуже на 5–20 и лучше на 101–300.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-20T05:08:48, commit `29a42b0` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261120-lgb-sizeweight-a10`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36595** |
| val NDCG@10 | 0.23695 |
| val NDCG@30 | 0.30676 |
| лучший шаг | 300 |
| train: лент / строк | 59,379 / 1,871,677 |
| признаков | 127 |
| время обучения, с | 486 |
| Δ к `E-20261116-lgb-item-stats-40` (95% CI) | -0.00108 [-0.00357, +0.00115] |

Срезы val NDCG:

- feed_size: 5-20: 0.5703 (2693), 21-50: 0.4025 (3286), 51-100: 0.3210 (3138), 101-300: 0.2662 (5306)
- history: 0: 0.3629 (194), 1-63: 0.3785 (1760), 64-255: 0.3685 (8293), 256: 0.3557 (4176)
<!-- results:end -->

## Выводы и решение

**Отклонено.** Δ к item-stats-40: **-0.00108**, CI включает 0. Крупные ленты не улучшились: 101–300 NDCG **0.2662** против 0.2671 у baseline; маленькие просели (5–20: **0.5703** против 0.5681). Мягкий upweight крупных лент не помогает: он меняет эффективный learning rate/распределение ошибок, а не даёт нового сигнала.

Сегментные веса в таком виде закрыты. Дальше имеет смысл не менять веса строк, а делать **large-feed specialist** или **targeted negative budget** для крупных лент.

**Все результаты — 40 train-шардов.**
