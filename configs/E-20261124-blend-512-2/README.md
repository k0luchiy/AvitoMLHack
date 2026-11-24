---
id: E-20261124-blend-512-2
hypothesis: H-018
status: draft
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-covis-full
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261124-blend-512-2

## Гипотеза

H-018 — смесь непохожих моделей. Проверяем, даёт ли covis-модель добавку к item-stats на полных данных, или сигналы слишком похожи.

## Что меняется

Только смесь: `E-20261124-lgb-item-stats-full` + `E-20261124-lgb-covis-full`, z-score внутри ленты, равные веса. Без обучения, минуты.

## Критерий успеха (до запуска)

- val NDCG > `lgb-covis-full` с 95% CI > 0;
- если Δ ≤ 0 или CI через 0 — covis не добавляет к item-stats, и трёхмодельная смесь с CatBoost строится только при сильной диверсификации.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
