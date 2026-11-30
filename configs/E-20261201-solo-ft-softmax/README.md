---
id: E-20261201-solo-ft-softmax
hypothesis: H-078
status: draft
owner: k0luchiy
created: 2026-12-01
baseline: E-20261130-solo-finetune-v2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-solo-ft-softmax

## Гипотеза

H-078 — Loss-diversity внутри `Solo`: `listwise_softmax` вместо `listwise_lambda_ndcg`.

## Почему и что меняется

На `Decoupled` замена softmax → LambdaNDCG дала +0.00163; проверяем обратное направление на `Solo` при бюджете 60k. Цель — не побить Solo, а получить ортогональный по лоссу чекпоинт для финальной смеси.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.3880 и within-feed Spearman с `solo-finetune-v2` ≤ 0.93;
- добавление в фиксированный `all-diverse` (вес 0.10 вместо части Solo) даёт Δ ≥ +0.0003 с CI > 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
