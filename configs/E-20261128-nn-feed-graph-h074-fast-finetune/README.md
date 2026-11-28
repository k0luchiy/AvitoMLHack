---
id: E-20261128-nn-feed-graph-h074-fast-finetune
hypothesis: H-074     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-fast-ple
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-h074-fast-finetune

## Гипотеза

H-074 — фаза 2: после pretrain на 06–16.09 дообучаем `256×4×8` на 17–19.09 с табличной
веткой и PLE. Проверяем, что двухфазная схема бьёт one-phase `v2-fast-ple`.

## Что меняется

Относительно `E-20261128-nn-feed-graph-v2-fast-ple`:
`init_weights="E-20261128-nn-feed-graph-h074-fast-pretrain"`, `lr=3e-4`, `max_steps=300000`,
`eval_every=25000`, `width=256`, `layers=4`, `heads=8`. `typed_edge_bias=False`, PLE on,
табличная ветка on, `eval_batch_feeds=64`, patience 8.

## Критерий успеха

До запуска: Δ val NDCG ≥ +0.001 к one-phase `v2-fast-ple` с нижней границей 95% CI > 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
