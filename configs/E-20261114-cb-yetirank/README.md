---
id: E-20261114-cb-yetirank
hypothesis: H-008     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
