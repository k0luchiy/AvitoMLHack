---
id: E-20261126-tournament-top30-gate
hypothesis: H-066
status: draft
owner: k0luchiy
created: 2026-11-26
baseline: E-20261124-blend-top3
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261126-tournament-top30-gate

## Гипотеза

H-066 — турнирный pairwise-компаратор для top-30. Error anatomy показывает, что
**62.5% positive-side loss** приходится на позитивы внутри top-30, но ниже идеальных мест;
скалярный скор сжимает сравнение A против B в одно число. Модель учит `P(A ≻ B)` на парах
train и переставляет только 30 финалистов базы, не меняя их состав (recall@30 сохраняется).

## Что меняется

Новый режим `tournament` в `training/tournament.py`; данные, окно 17–19.09 и кэши — как у
`E-20261124-lgb-covis-full`. Это **гейт** на 170 train-шардах: пары «позитив против 10
сэмплированных негативов» (обе стороны, seed 42), ~81 разностный признак (`f1–f5`, `dot`,
`cos`, `h_*`, `it_*`, `cf_*`, `feed_size` и их `_rk`/`_dm`), плюс `same_category` и
`cat_share_diff`. LightGBM `binary`, 31 лист, lr 0.05, до 400 деревьев, early stopping на
10% train-лент (не на val). Агрегация — Copeland; non-finalists сохраняют базовый порядок.

## Критерий успеха (до запуска)

- Δ полного val NDCG ≥ **+0.0005** к `E-20261124-blend-top3`;
- нижняя граница 95% CI > 0 хотя бы по полному NDCG или по NDCG@30
  (`vs_baseline_ndcg30` в `results.json`);
- NDCG@30 не проседает, top-30 set не меняется.

Если гейт не проходит — H-066 не масштабируется на 512 шардов, решение `rejected`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
