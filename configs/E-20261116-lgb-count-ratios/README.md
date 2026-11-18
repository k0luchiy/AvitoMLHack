---
id: E-20261116-lgb-count-ratios
hypothesis: H-035     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-16
baseline: E-20261116-lgb-item-stats-40
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36422        # written by tools/train.py
delta: -0.00281          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00506, -0.00052] # written by tools/train.py
---

# E-20261116-lgb-count-ratios

## Гипотеза

H-035 — Нормированные счётчики истории (общее описание — в `HYPOTHESES.md`).

## Что меняется

Добавлены 17 отношений счётчиков истории к `hist_len`: `h_cnt_t1..t10_frac`, `h_n06/08/09_frac`, `u_n_frac`, `s1_cnt16/64_frac`, `cat_cnt16_frac` (`data.count_ratios=True`). Абсолютные счётчики остаются; модель, item-stats и 40 train-шардов — как в baseline.

## Критерий успеха

Δ val NDCG ≥ **+0.001** к `E-20261116-lgb-item-stats-40` (0.36703), нижняя граница 95% CI парного бутстрепа > 0. Если Δ < +0.001 или CI включает 0 — гипотеза отклоняется.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-16T16:21:54, commit `ab714d0` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261116-lgb-count-ratios`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36422** |
| val NDCG@10 | 0.23544 |
| val NDCG@30 | 0.30440 |
| лучший шаг | 200 |
| train: лент / строк | 59,379 / 1,871,677 |
| признаков | 141 |
| время обучения, с | 630 |
| Δ к `E-20261116-lgb-item-stats-40` (95% CI) | -0.00281 [-0.00506, -0.00052] |

Срезы val NDCG:

- feed_size: 5-20: 0.5659 (2693), 21-50: 0.3992 (3286), 51-100: 0.3234 (3138), 101-300: 0.2643 (5306)
- history: 0: 0.3580 (194), 1-63: 0.3829 (1760), 64-255: 0.3664 (8293), 256: 0.3524 (4176)
<!-- results:end -->

## Выводы и решение

**Отклонено.** 0.36422 против 0.36703: Δ **−0.00281** [−0.00506, −0.00052], CI не включает 0. Нормировка счётчиков не помогает: модель уже использует `hist_len` и контекстные `_rk`/`_dm`, а новые отношения добавляют шум/дублирование. Вместе с H-033 (cap) и H-030 (drop `h_cnt_t1`) это закрывает направление «чинить счётчики истории» для GBDT: ни cap, ни drop, ни нормировка не дают прироста.

**Все результаты — 40 train-шардов из 512.** Абсолютные значения не сравнимы с 170-шардовыми запусками.
