---
id: E-20261126-nn-moddrop-decay
hypothesis: H-063     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: antigravity
created: 2026-11-26
baseline: E-20261126-next-item-gpu-control
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261126-nn-moddrop-decay

## Гипотеза

H-063 — Modality Dropout (`f1–f5` и `user_embedding`) в `NNRanker` для обучения ветки истории (общее описание — в `HYPOTHESES.md`).
Шаг 1A: линейное затухание `modality_dropout: 0.5 → 0.0` за первые 50% шагов.

## Что меняется

Как в `E-20261126-nn-moddrop-p25`, но `modality_dropout=0.50`, `modality_dropout_end=0.0`, `modality_dropout_decay_frac=0.5`.

## Критерий успеха

`val NDCG` выше `0.34832` с нижней границей 95% CI > 0 и сравнение с фиксированным `p=0.25`; рост на длинных историях без провала на `history 0` (`Δ >= −0.005`).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
