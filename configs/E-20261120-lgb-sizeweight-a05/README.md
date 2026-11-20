---
id: E-20261120-lgb-sizeweight-a05
hypothesis: H-048     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-20
baseline: E-20261116-lgb-item-stats-40
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36602        # written by tools/train.py
delta: -0.00101          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00332, 0.00124] # written by tools/train.py
---

# E-20261120-lgb-sizeweight-a05

## Гипотеза

H-048 — Мягкий upweight крупных лент (общее описание — в `HYPOTHESES.md`).

## Что меняется

`data.feed_weight="size_power"`, `alpha=0.5`: вес строки `(feed_size/median)^alpha`, clip [0.5, 1.5], среднее 1. В отличие от H-034, крупные ленты получают больше веса, а не все одинаково.

## Критерий успеха

Δ val NDCG ≥ **+0.001** к item-stats-40, нижняя граница 95% CI > 0. Дополнительно: не хуже на 5–20 и лучше на 101–300.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-20T04:59:08, commit `29a42b0` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261120-lgb-sizeweight-a05`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36602** |
| val NDCG@10 | 0.23760 |
| val NDCG@30 | 0.30539 |
| лучший шаг | 300 |
| train: лент / строк | 59,379 / 1,871,677 |
| признаков | 127 |
| время обучения, с | 495 |
| Δ к `E-20261116-lgb-item-stats-40` (95% CI) | -0.00101 [-0.00332, +0.00124] |

Срезы val NDCG:

- feed_size: 5-20: 0.5633 (2693), 21-50: 0.4032 (3286), 51-100: 0.3255 (3138), 101-300: 0.2669 (5306)
- history: 0: 0.3546 (194), 1-63: 0.3804 (1760), 64-255: 0.3682 (8293), 256: 0.3562 (4176)
<!-- results:end -->

## Выводы и решение

**Отклонено.** Δ к item-stats-40: **-0.00101**, CI включает 0. Крупные ленты не улучшились: 101–300 NDCG **0.2669** против 0.2671 у baseline; маленькие просели (5–20: **0.5633** против 0.5681). Мягкий upweight крупных лент не помогает: он меняет эффективный learning rate/распределение ошибок, а не даёт нового сигнала.

Сегментные веса в таком виде закрыты. Дальше имеет смысл не менять веса строк, а делать **large-feed specialist** или **targeted negative budget** для крупных лент.

**Все результаты — 40 train-шардов.**
