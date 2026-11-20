---
id: E-20261121-single-pos-weight
hypothesis: H-051
status: draft
owner: k0luchiy
created: 2026-11-21
baseline: E-20261116-lgb-item-stats-40
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261121-single-pos-weight

## Гипотеза

H-051 — Специальная цель для single-positive feeds. Ленты с одним позитивом дают 74.9% всего NDCG-loss: любое смещение позитива вниз почти целиком теряет NDCG ленты.

## Что меняется

Базовый конфиг `E-20261116-lgb-item-stats-40`. Вес строк лент с ровно одним позитивом удваивается (`feed_weight="single_pos"`, `pos_weight_alpha=1.0`), веса нормализуются к среднему 1. Код: `src/avito_rank/training/weights.py`, `runner.py`.

## Критерий успеха (до запуска)

- NDCG / recall@30 на срезе `n_pos_bin=1` растёт;
- нет просадки на `n_pos_bin=2` и `3+` с CI < 0;
- общий Δ val NDCG ≥ +0.001, 95% CI не включает 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
