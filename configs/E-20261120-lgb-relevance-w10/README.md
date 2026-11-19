---
id: E-20261120-lgb-relevance-w10
hypothesis: H-047     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-20
baseline: E-20261119-lgb-relevance
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36939        # written by tools/train.py
delta: -0.00044          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00183, 0.00101] # written by tools/train.py
---

# E-20261120-lgb-relevance-w10

## Гипотеза

H-047 — Калибровка P(y=1) и positive weighting (общее описание — в `HYPOTHESES.md`).

## Что меняется

Тот же binary LightGBM, что `E-20261119-lgb-relevance`, с `scale_pos_weight=10`. Это prior shift: модель должна сильнее штрафовать пропуск позитивов; p сместится вверх. Отдельно raw p и OOF isotonic-калибровка сравниваются по Brier/ECE и 5% bins.

## Критерий успеха

`weight` повышает p позитивов и, возможно, recall; калибровка должна исправить вероятность. NDCG сравнивается отдельно: если порядок не изменился, метрика останется той же. Ожидание: p станет выше, но после калибровки максимум будет ограничен реальной precision, а не 0.9.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-20T03:51:30, commit `e76acfb` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261120-lgb-relevance-w10`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36939** |
| val NDCG@10 | 0.24174 |
| val NDCG@30 | 0.31088 |
| лучший шаг | 400 |
| train: лент / строк | 59,379 / 1,871,677 |
| признаков | 127 |
| время обучения, с | 320 |
| Δ к `E-20261119-lgb-relevance` (95% CI) | -0.00044 [-0.00183, +0.00101] |

Срезы val NDCG:

- feed_size: 5-20: 0.5705 (2693), 21-50: 0.4045 (3286), 51-100: 0.3287 (3138), 101-300: 0.2697 (5306)
- history: 0: 0.3645 (194), 1-63: 0.3828 (1760), 64-255: 0.3716 (8293), 256: 0.3595 (4176)
<!-- results:end -->

## Выводы и решение

Weight повысил raw p (max 0.82/0.89), но после 5-fold isotonic-калибровки max p снова **~0.060**, а Brier/ECE почти совпадают с raw. NDCG: **0.36809** (`weight=5`) и **0.36939** (`weight=10`) против **0.36983** у raw — прироста нет.

То есть positive weighting меняет шкалу, но не создаёт уверенность: реальная доля позитивов в верхнем калиброванном бакете ~7%. Калибровка честно показывает, что сигнала для p>0.5 нет. Нужны лучшие признаки/данные/two-stage, а не prior shift.

**Все результаты — 40 train-шардов; calibration — OOF по пользователям.**
