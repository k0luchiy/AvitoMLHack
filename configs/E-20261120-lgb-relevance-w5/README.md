---
id: E-20261120-lgb-relevance-w5
hypothesis: H-047     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-20
baseline: E-20261119-lgb-relevance
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36809        # written by tools/train.py
delta: -0.00173          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00307, -0.0003] # written by tools/train.py
---

# E-20261120-lgb-relevance-w5

## Гипотеза

H-047 — Калибровка P(y=1) и positive weighting (общее описание — в `HYPOTHESES.md`).

## Что меняется

Тот же binary LightGBM, что `E-20261119-lgb-relevance`, с `scale_pos_weight=5`. Это prior shift: модель должна сильнее штрафовать пропуск позитивов; p сместится вверх. Отдельно raw p и OOF isotonic-калибровка сравниваются по Brier/ECE и 5% bins.

## Критерий успеха

`weight` повышает p позитивов и, возможно, recall; калибровка должна исправить вероятность. NDCG сравнивается отдельно: если порядок не изменился, метрика останется той же. Ожидание: p станет выше, но после калибровки максимум будет ограничен реальной precision, а не 0.9.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-20T03:44:20, commit `e76acfb` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261120-lgb-relevance-w5`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36809** |
| val NDCG@10 | 0.24062 |
| val NDCG@30 | 0.30963 |
| лучший шаг | 250 |
| train: лент / строк | 59,379 / 1,871,677 |
| признаков | 127 |
| время обучения, с | 341 |
| Δ к `E-20261119-lgb-relevance` (95% CI) | -0.00173 [-0.00307, -0.00030] |

Срезы val NDCG:

- feed_size: 5-20: 0.5719 (2693), 21-50: 0.4013 (3286), 51-100: 0.3261 (3138), 101-300: 0.2689 (5306)
- history: 0: 0.3559 (194), 1-63: 0.3793 (1760), 64-255: 0.3709 (8293), 256: 0.3584 (4176)
<!-- results:end -->

## Выводы и решение

Weight повысил raw p (max 0.82/0.89), но после 5-fold isotonic-калибровки max p снова **~0.060**, а Brier/ECE почти совпадают с raw. NDCG: **0.36809** (`weight=5`) и **0.36939** (`weight=10`) против **0.36983** у raw — прироста нет.

То есть positive weighting меняет шкалу, но не создаёт уверенность: реальная доля позитивов в верхнем калиброванном бакете ~7%. Калибровка честно показывает, что сигнала для p>0.5 нет. Нужны лучшие признаки/данные/two-stage, а не prior shift.

**Все результаты — 40 train-шардов; calibration — OOF по пользователям.**
