---
id: E-20261128-nn-feed-graph-h074-ple-pretrain
hypothesis: H-074     # from HYPOTHESES.md
status: abandoned            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-h074-pretrain
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-h074-ple-pretrain

## Гипотеза

H-074 — двухфазный pretrain → finetune для Feed-Graph (06–16.09 → 17–19.09).
Фаза 1: контентно-графовый бэкбон `256×4×8` на 2.39M лент без `item_stats`/`cf1`/табличной
ветки, но с in-feed PLE после фикса рангов. PLE даёт фазе 1 числовые in-feed сигналы,
которых у неё иначе нет (табличная ветка отключена).

## Что меняется

Относительно `E-20261128-nn-feed-graph-h074-pretrain` (no-PLE): `use_numeric_ple=True`,
`eval_batch_feeds=64`, patience 8. `lr=5e-4`, `width=256`, `layers=4`, `heads=8`,
`train_until="2026-09-17"` без изменений.

## Критерий успеха

До запуска: pretrain доходит до последнего eval без PLE-зависаний (первый eval ≤ ~25k шагов)
и его val NDCG не ниже no-PLE pretrain. Главный критерий — у finetune
`E-20261128-nn-feed-graph-h074-ple-finetune` (см. его README).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Run отменён: при `--mem=20G` и `typed_edge_bias=True` скорость была ~6.4 s/шаг
(47 шагов за 5 минут), первый eval на 25k не успевал до лимита. Заменён на
`E-20261128-nn-feed-graph-h074-fast-pretrain` (typed bias off, PLE on).
