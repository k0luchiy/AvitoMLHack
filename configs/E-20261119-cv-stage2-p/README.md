---
id: E-20261119-cv-stage2-p
hypothesis: H-027     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-19
baseline: E-20261116-cv-stage2-blend40
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37134        # written by tools/train.py
delta: -0.00037          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00103, 0.00028] # written by tools/train.py
---

# E-20261119-cv-stage2-p

## Гипотеза

H-027 — Вторая ступень на val: малый бустинг от скора смеси (`init_score`) (общее описание — в `HYPOTHESES.md`).

## Что меняется

Тот же second stage, что `E-20261116-cv-stage2-blend40`, но в признаки добавлен `stack__E-20261119-lgb-relevance` — вероятность `P(y=1)` из бинарной модели. База скора остаётся `E-20261116-blend-40-2`; `cv.init_from` не меняется.

## Критерий успеха

Δ OOF val NDCG ≥ **+0.001** к `E-20261116-cv-stage2-blend40` (0.37172), нижняя граница 95% CI > 0. Если прироста нет — `P(y=1)` не добавляет к second stage.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-19T21:12:32, commit `f43003b` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261119-cv-stage2-p`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37134** |
| val NDCG@10 | 0.24569 |
| val NDCG@30 | 0.31363 |
| лучший шаг | 80 |
| train: лент / строк | 14,423 / 1,389,971 |
| признаков | 128 |
| время обучения, с | 172 |
| Δ к `E-20261116-cv-stage2-blend40` (95% CI) | -0.00037 [-0.00103, +0.00028] |

Срезы val NDCG:

- feed_size: 5-20: 0.5697 (2693), 21-50: 0.4102 (3286), 51-100: 0.3301 (3138), 101-300: 0.2710 (5306)
- history: 0: 0.3685 (194), 1-63: 0.3876 (1760), 64-255: 0.3730 (8293), 256: 0.3613 (4176)
<!-- results:end -->

## Выводы и решение

**Отклонено.** Вторая ступень с `P(y=1)` как признаком дала **0.37134** против 0.37172 у stage2 без неё: Δ **−0.00037** [−0.00103, +0.00028], CI включает 0. Критерий +0.001 не выполнен.

`P(y=1)` не добавляет к second stage: информация о релевантности уже почти полностью содержится в базовых признаках и скорректированном blend. Это согласуется с H-041: `P(y=1)` сильна сама по себе, но не комплементарна текущему base.

**Все результаты — 40-шардовая база; val полный, OOF по пользователям.**
