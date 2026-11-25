---
id: E-20261125-mono-astrocyte
hypothesis: H-058     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-25
baseline: E-20261125-mono-stm
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261125-mono-astrocyte

## Гипотеза

Проверяем, помогает ли астроцитарная модуляция нейроморфной памяти удерживать полезный сигнал в истории. Общее описание в `HYPOTHESES.md` (H-058).

## Что меняется

Включаем астроцитарную модуляцию памяти. Seed, входы и бюджет обучения наследуются от контроля.

## Критерий успеха

На полном val Δ NDCG ≥ +0.001 к той же модели с памятью без астроцитарной модуляции, нижняя граница парного 95% CI выше нуля. Для интерпретации смотрим срез по длине истории и время обучения.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
