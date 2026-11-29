---
id: E-20261130-solo-finetune-v2
hypothesis: H-078
status: draft
owner: k0luchiy
created: 2026-11-30
baseline: E-20261129-solo-gate2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261130-solo-finetune-v2

## Гипотеза

H-078 — Фаза 2 SoloTransformer: finetune от готового контентного претрейна.

## Что меняется

Претрейн `E-20261129-solo-pretrain` закончен с **0.38498 @190k**, gate2 — **0.38418 @50k**.
Finetune на 17–19.09 с `init_weights` от претрейна, `.2x LR` на бэкбоне, 200k шагов,
`checkpoints/` и лимитом 32 ч.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.38500** (цель H-078) и Δ к gate2 ≥ +0.001 с CI > 0;
- без просадки на `history=0` и с ростом на `101-300`/`n_pos=1`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
