---
id: E-20261124-cb-covis-full
hypothesis: H-008
status: draft
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-item-stats-full
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261124-cb-covis-full

## Гипотеза

H-008 — CatBoost YetiRank на тех же признаках. На 170 шардах `cb-covis` дал 0.3779; модель непохожа на LightGBM и ценна для смеси даже при равном одиночном NDCG.

## Что меняется

Конфиг `E-20261114-cb-covis` с `data.train_files=0`: те же covis-признаки `cf1`, YetiRank, 1500 раундов, early stopping. Seed 42.

## Критерий успеха (до запуска)

- val NDCG > 0.37361 у baseline;
- либо заметная диверсификация скоров (ранговая корреляция с `lgb-covis-full` < 0.95) при NDCG не ниже baseline;
- сегменты не проседают.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
