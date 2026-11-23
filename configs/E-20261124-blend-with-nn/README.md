---
id: E-20261124-blend-with-nn
hypothesis: H-018
status: draft
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-blend-top3
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261124-blend-with-nn

## Гипотеза

H-018 — добавление сетевой модели в смесь. Исторически NN был слаб (0.3622), но в смеси давал +0.0005; на полных данных и с правильной архитектурой вклад может быть больше.

## Что меняется

Смесь `blend-top3` плюс `E-20261124-nn-listwise-full`, равные веса, z-score внутри ленты. Без обучения.

## Критерий успеха (до запуска)

- val NDCG > `blend-top3` с 95% CI > 0;
- если эффект через 0 — NN оставляем только как диагностику, в финальную смесь не берём.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
