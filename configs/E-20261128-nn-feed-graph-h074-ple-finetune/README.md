---
id: E-20261128-nn-feed-graph-h074-ple-finetune
hypothesis: H-074     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-h074-finetune
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261128-nn-feed-graph-h074-ple-finetune

## Гипотеза

H-074 — двухфазный pretrain → finetune. Фаза 2: после PLE-pretrain на 06–16.09
дообучаем `256×4×8` на 17–19.09 с табличной веткой **и** in-feed PLE.
Проверяем, что двухфазная схема с PLE бьёт finetune без pretrain и обычный one-phase
`v2-rich-ple`.

## Что меняется

Относительно `E-20261128-nn-feed-graph-h074-finetune` (no-PLE): `use_numeric_ple=True`,
`eval_batch_feeds=64`, patience 8, `init_weights="E-20261128-nn-feed-graph-h074-ple-pretrain"`.
Табличная ветка, `lr=3e-4` и окно 17–19.09 сохранены.

## Критерий успеха

До запуска: Δ val NDCG ≥ +0.001 к `E-20261128-nn-feed-graph-h074-finetune` (no-PLE pretrain →
finetune) с нижней границей 95% CI > 0; дополнительно сравнение с one-phase `v2-rich-ple`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
