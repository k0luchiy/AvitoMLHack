---
id: E-20261129-h074-fast-ft-v2
hypothesis: H-074
status: draft
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-feed-graph-h074-fast-finetune
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261129-h074-fast-ft-v2

## Гипотеза

H-074 — H-074 v2: finetune `FeedGraph 256×4` с дифференциальным LR (`backbone_lr_mult=0.2`).

## Что меняется

Старт от готового `h074-fast-pretrain` (0.37810). Прошлый finetune пиковал на 50k
(0.38510) и деградировал до 0.38393 к 250k, потому что бэкбон 4M и новая табличная
голова обучались с одинаковым `lr=3e-4`. Теперь бэкбон получает `0.2×lr`,
`collab_row_dropout=0.3`, `eval_every=10000`, `max_steps=150000` и `checkpoints/`.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.38510** (прошлый best) и Δ ≥ +0.001 с нижней границей 95% CI > 0;
- срез `history=0` не ниже 0.3748 (у прошлого finetune);
- смоук скорости и отсутствие OOM на A100 до полного запуска.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
