---
id: E-20261126-nn-moddrop-p25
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

# E-20261126-nn-moddrop-p25

## Гипотеза

H-071 — Modality Dropout (`f1–f5` и `user_embedding`) в `NNRanker` для обучения ветки истории (общее описание — в `HYPOTHESES.md`).
Шаг 1A: проверка фиксированного `modality_dropout=0.25` только для лент с `history_len > 0` на точных данных `control` (3 072 реальные ленты).

## Что меняется

В отличие от `E-20261126-next-item-gpu-control`, во время обучения (`model.train()`) для лент с непустой историей с вероятностью `p=0.25` обнуляются `f1–f5`, `user_embedding` и `cos(user, cand)`. Оценка `val` каждые 48 шагов (4 контрольные точки).

## Критерий успеха

`val NDCG` выше `0.34832` с нижней границей 95% CI > 0; рост на срезах `history 64–255` и `history 256`; на `history 0` просадка не глубже `Δ >= −0.005`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
