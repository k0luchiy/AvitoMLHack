---
id: E-20261121-inversion-proxy
hypothesis: H-057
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

# E-20261121-inversion-proxy

## Гипотеза

H-057 — Weighted inversion loss как surrogate NDCG. Инверсии негативов не аддитивны к NDCG; нужен surrogate, штрафующий негативы над позитивами с учётом дисконта позиций.

## Что меняется

Базовый конфиг `E-20261116-lgb-item-stats-40`. Реализован **прокси**: веса строк `w = 1 + α / log2(pos+2)` для негативов (`pos` — только в train loss, не признак). Полноценный custom pairwise objective с margin по позициям — отдельная будущая работа. Код: `src/avito_rank/training/weights.py::inversion_proxy_weights`.

## Критерий успеха (до запуска)

- `miss@30` и число негативов в top-30 падают, recall@30 не падает;
- общий Δ val NDCG ≥ +0.001, 95% CI не включает 0;
- если прокси не работает, custom objective не строить.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
