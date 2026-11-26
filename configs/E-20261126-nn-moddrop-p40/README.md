---
id: E-20261126-nn-moddrop-p40
hypothesis: H-071     # from HYPOTHESES.md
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

# E-20261126-nn-moddrop-p40

## Гипотеза

H-071 — Modality Dropout (`f1–f5` и `user_embedding`) в `NNRanker` для обучения ветки истории (общее описание — в `HYPOTHESES.md`).
Шаг 1A: проверка более агрессивного `modality_dropout=0.40`.

## Что меняется

Как в `E-20261126-nn-moddrop-p25`, но `nn.modality_dropout=0.40`.

## Критерий успеха

`val NDCG` выше `0.34832` с нижней границей 95% CI > 0; рост на срезах `history 64–255` и `history 256`; на `history 0` просадка не глубже `Δ >= −0.005`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
