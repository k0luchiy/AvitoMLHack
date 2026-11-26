---
id: E-20261126-nn-history-moddrop
hypothesis: H-071     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: antigravity
created: 2026-11-26
baseline: E-20261114-nn-history
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261126-nn-history-moddrop

## Гипотеза

H-071 — Modality Dropout (`f1–f5` и `user_embedding`) в `NNRanker` для обучения ветки истории (общее описание — в `HYPOTHESES.md`).
Шаг 1B: масштабирование лучшего режима Modality Dropout на полную конфигурацию `E-20261114-nn-history` (`width=128, batch=64, AMP, workers=4`, 512 шардов).

## Что меняется

Полный конфиг `E-20261114-nn-history` + `nn.modality_dropout=0.25` (уточнить по итогам Шага 1A до запуска).

## Критерий успеха

`val NDCG` выше `E-20261114-nn-history` (`0.36217`) с 95% CI > 0, и проверка бленда с `E-20261114-blend-covis` по сетке `w ∈ {0.02, 0.05, 0.10, 0.15, 0.20}`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
