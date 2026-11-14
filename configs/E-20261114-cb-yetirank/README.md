---
id: E-20261114-cb-yetirank
hypothesis: H-008     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37236        # written by tools/train.py
delta: 0.00084           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00114, 0.00306] # written by tools/train.py
---

# E-20261114-cb-yetirank

## Гипотеза

H-008 — Смешивание бустингов разных семейств (CatBoost YetiRank на тех же признаках) (общее описание — в `HYPOTHESES.md`).
Первая часть: обучаем второе семейство бустинга — CatBoost YetiRank (симметричные деревья, другой ранговый лосс) —
на тех же данных и признаках, что `E-20261113-lgb-item-stats`. Сам по себе он не обязан выигрывать: польза
ожидается от смеси. Смесь с LightGBM-участниками — отдельный эксперимент после этого запуска.

## Что меняется

Только модель: `catboost_ranker` (`src/avito_rank/models/catboost_ranker.py`, PR #40) с параметрами
`configs/_base_/catboost.py` (YetiRank, depth 8, lr 0.1, l2 10, до 1500 деревьев, шаг выбирается по полному val
каждые 100 деревьев). Данные: те же 170 шардов 17–19.09, 40 случайных негативов, item stats, 127 признаков;
`category_id` — числовой (у CatBoost нет пути для float-матрицы с категориальными).

## Критерий успеха

Одиночная модель: «accepted», если Δ к `E-20261113-lgb-item-stats` ≥ 0 (CI может включать 0) — тогда модель
годится в смесь; «rejected», если верхняя граница CI < −0.003 (слишком слаба, чтобы ждать пользы в смеси);
иначе — «inconclusive». Главный критерий H-008 проверяет эксперимент смеси.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-14T15:12:12, commit `4daaf39`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261114-cb-yetirank`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37236** |
| val NDCG@10 | 0.24645 |
| val NDCG@30 | 0.31466 |
| лучший шаг | 1400 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 127 |
| время обучения, с | 3484 |
| Δ к `E-20261113-lgb-item-stats` (95% CI) | +0.00084 [-0.00114, +0.00306] |

Срезы val NDCG:

- feed_size: 5-20: 0.5705 (2693), 21-50: 0.4112 (3286), 51-100: 0.3306 (3138), 101-300: 0.2725 (5306)
- history: 0: 0.3689 (194), 1-63: 0.3897 (1760), 64-255: 0.3745 (8293), 256: 0.3610 (4176)
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
