---
id: E-20261116-lgb-item-stats-40
hypothesis: H-003     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-16
baseline: null
decision: accepted           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36703        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261116-lgb-item-stats-40

## Гипотеза

H-003 — Статистики объявлений по train (CTR, CTR с поправкой на позицию, частота показов, средняя позиция у прод-ранкера) (общее описание — в `HYPOTHESES.md`).
Что именно проверяет этот эксперимент.

## Что меняется

Отличия от `baseline` (конфиг, признаки, модель). Код меняется в `src/`, здесь только ссылки.

## Критерий успеха

Задаётся до запуска. Например: Δ val NDCG ≥ +0.002 и 95% CI парного бутстрепа не включает 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-16T04:36:40, commit `a41f20d` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261116-lgb-item-stats-40`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36703** |
| val NDCG@10 | 0.23895 |
| val NDCG@30 | 0.30795 |
| лучший шаг | 100 |
| train: лент / строк | 59,379 / 1,871,677 |
| признаков | 127 |
| время обучения, с | 447 |

Срезы val NDCG:

- feed_size: 5-20: 0.5681 (2693), 21-50: 0.4019 (3286), 51-100: 0.3270 (3138), 101-300: 0.2671 (5306)
- history: 0: 0.3541 (194), 1-63: 0.3812 (1760), 64-255: 0.3683 (8293), 256: 0.3591 (4176)
<!-- results:end -->

## Выводы и решение

40-шардовый baseline для серии абляций: val NDCG **0,36703**, 127 признаков, 1 871 677 строк / 251 726 лент, лучший шаг 100.

Используется как точка отсчёта для drop-экспериментов. Официальный 170-шардовый baseline — 0,37152; разница ожидаема из-за меньшего объёма train.

**Все результаты — 40 train-шардов из 512** (`train_from=2026-09-17`, item-stats до 15.09, 40 негативов, seed 42, полный val). Абсолютные числа не сравнимы с 170-шардовыми запусками; сравнимы только Δ внутри этой серии.
