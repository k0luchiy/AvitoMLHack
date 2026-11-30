---
id: E-20261201-fg-h074-ft-lambda
hypothesis: H-074
status: draft
owner: k0luchiy
created: 2026-12-01
baseline: E-20261128-nn-feed-graph-h074-fast-finetune
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-fg-h074-ft-lambda

## Гипотеза

H-074 — Целевой тест `FeedGraph H-074` с `listwise_lambda_ndcg`.

## Почему и что меняется

`FeedGraph H-074` (0.38510) при весе 10% даёт нулевой маржинальный вклад в `all-diverse` (−0.00006) и тянет вниз `101–300` (−0.00015), хотя и помогает на `history=0` (+0.0078). На `Decoupled` LambdaNDCG поднял именно `101–300` и агрегат. Меняем только `loss`.

## Критерий успеха (до запуска)

- Δ ≥ +0.001 к `0.38510` с нижней границей 95% CI > 0 и рост `101–300` выше 0.2812;
- после замены чекпоинта в `all-diverse` на тех же 10% — Δ ≥ 0 к текущим 0.39199.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
