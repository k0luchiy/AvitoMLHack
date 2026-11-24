---
id: E-20261124-nn-multitask-full
hypothesis: H-042
status: draft
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-nn-listwise-full
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261124-nn-multitask-full

## Гипотеза

H-042 — multi-task: общий encoder, две головы (ранжирование `ListMLE` и `P(y=1)` с BCE), вероятность становится обучающим сигналом, а не post-hoc признаком. На 8 шардах CPU smoke дал 0.3548; полный GPU-запуск не проводился.

## Что меняется

Конфиг `E-20261119-nn-multitask-listmle` с полными шардами, CUDA, 60 000 шагов, `prob_weight=0.1`, early stopping. Сравнение — с обычным NN (`E-20261124-nn-listwise-full`).

## Критерий успеха (до запуска)

- val NDCG ≥ у `nn-listwise-full` (или в пределах шума, но с лучшей калибровкой вероятностной головы);
- сохранённая `prob_pred.parquet` имеет Brier/ECE лучше константы;
- если голова не влияет на порядок — гипотеза отклоняется.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
