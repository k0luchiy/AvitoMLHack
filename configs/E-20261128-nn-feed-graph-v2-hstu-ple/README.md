---
id: E-20261128-nn-feed-graph-v2-hstu-ple
hypothesis: H-073     # from HYPOTHESES.md
status: abandoned            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-rich-ple
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-v2-hstu-ple

## Гипотеза

H-073 — Feed-Graph v2, часть про pointwise (HSTU) attention для крупных лент.
Проверяет, что HSTU не размывает softmax на лентах `101-300`, когда PLE-признаки уже
доступны, и даёт прирост к `v2-rich-ple` на полном val.

## Что меняется

Относительно `E-20261128-nn-feed-graph-v2-rich-ple`: только `pointwise="hstu"`.
Всё остальное (PLE, `typed_edge_bias`, `modern_block`, `collab_row_dropout`, `lr=5e-4`,
`eval_batch_feeds=64`, patience 8) наследуется.

## Критерий успеха

До запуска: Δ val NDCG ≥ +0.001 к `v2-rich-ple` с нижней границей 95% CI > 0 **или**
заметное сокращение просадки на `feed_size=101-300` без ухудшения агрегата больше чем на 0.0005.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Run отменён вместе с `v2-rich-ple` из-за OOM при `--mem=20G`; заменён на
`E-20261128-nn-feed-graph-v2-fast-hstu` (typed bias off, PLE on).
