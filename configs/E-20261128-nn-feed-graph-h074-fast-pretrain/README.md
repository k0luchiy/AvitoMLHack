---
id: E-20261128-nn-feed-graph-h074-fast-pretrain
hypothesis: H-074     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-h074-pretrain
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-h074-fast-pretrain

## Гипотеза

H-074 — двухфазный pretrain → finetune, фаза 1 на GPU-быстром графе.
`typed_edge_bias` выключен (на A100 он давал ~100× замедление), PLE включён после фикса рангов.
Проверяем, что pretrain на 2.39M лент 06–16.09 идёт с нормальной скоростью и даёт
содержательный старт для finetune.

## Что меняется

Относительно `E-20261128-nn-feed-graph-h074-pretrain`: `typed_edge_bias=False`,
`use_numeric_ple=True`, `eval_batch_feeds=64`, `lr=5e-4`, patience 8.
`width=256`, `layers=4`, `heads=8`, окно `train_until="2026-09-17"`, без табличной ветки.

## Критерий успеха

До запуска: первый eval на 25k не позже ~1 часа, pretrain не падает по OOM/таймауту.
Главный критерий — finetune `E-20261128-nn-feed-graph-h074-fast-finetune`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
