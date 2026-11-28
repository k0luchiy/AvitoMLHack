---
id: E-20261128-nn-feed-graph-v2-fast-hstu
hypothesis: H-073     # from HYPOTHESES.md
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

# E-20261128-nn-feed-graph-v2-fast-hstu

## Гипотеза

H-073 — pointwise HSTU attention для крупных лент. Проверяет, что HSTU не размывает
softmax на `feed_size=101-300` и даёт прирост к быстрому PLE-графу.

## Что меняется

Относительно `E-20261128-nn-feed-graph-v2-fast-ple`: только `pointwise="hstu"`.
Всё остальное наследуется (`typed_edge_bias=False`, `modern_block=True`, PLE, `lr=5e-4`,
`eval_batch_feeds=64`, patience 8).

## Критерий успеха

До запуска: Δ val NDCG ≥ +0.001 к `v2-fast-ple` с нижней границей 95% CI > 0 **или**
сокращение просадки на `101-300` без ухудшения агрегата больше чем на 0.0005.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
