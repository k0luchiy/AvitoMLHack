---
id: E-20261119-lgb-relevance
hypothesis: H-041     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-19
baseline: E-20261116-lgb-item-stats-40
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36983        # written by tools/train.py
delta: 0.00279           # written by tools/train.py (vs baseline)
delta_ci95: [0.00066, 0.00499] # written by tools/train.py
---

# E-20261119-lgb-relevance

## Гипотеза

H-041 — Relevance probability P(y=1) и её блендинг с base (общее описание — в `HYPOTHESES.md`).

## План

1. Обучить бинарный LightGBM `P(y=1)` на тех же 127 признаках и 40 train-шардах.
2. Оценить NDCG при сортировке по `p`.
3. Смешать с `E-20261116-blend-40-2`: z-score внутри ленты, равные веса.
4. Сравнить blended NDCG с base через paired bootstrap.

## Критерий успеха

`p` в одиночку может быть хуже base — это диагностика. Основной критерий: смесь `P(y=1)` + base даёт **Δ ≥ +0.001** к `E-20261116-blend-40-2`, нижняя граница 95% CI > 0. Если нет — бинарная вероятность не добавляет сигнала к текущему base.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-19T20:53:44, commit `445f3f5` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261119-lgb-relevance`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36983** |
| val NDCG@10 | 0.24226 |
| val NDCG@30 | 0.31117 |
| лучший шаг | 450 |
| train: лент / строк | 59,379 / 1,871,677 |
| признаков | 127 |
| время обучения, с | 311 |
| Δ к `E-20261116-lgb-item-stats-40` (95% CI) | +0.00279 [+0.00066, +0.00499] |

Срезы val NDCG:

- feed_size: 5-20: 0.5721 (2693), 21-50: 0.4048 (3286), 51-100: 0.3294 (3138), 101-300: 0.2695 (5306)
- history: 0: 0.3610 (194), 1-63: 0.3825 (1760), 64-255: 0.3721 (8293), 256: 0.3603 (4176)
<!-- results:end -->

## Выводы и решение

**P(y=1) — сильный самостоятельный сигнал, но не лучше текущего blend.**

- `P(y=1)` даёт **0.36983** против 0.36703 у item-stats-40: Δ **+0.00279** [+0.00066, +0.00499]. Как одиночная модель вероятности релевантности это лучше item-stats.
- Но base blend-40-2 — **0.37055**, то есть `P(y=1)` в одиночку всё ещё ниже blend-40-2.
- Главный критерий H-041 — прирост смеси — проверяется в `E-20261119-blend-relevance`; там равная смесь дала только +0.00012 с CI через 0, поэтому H-041 в части blend не подтверждена.

**Все результаты — 40 train-шардов.**
