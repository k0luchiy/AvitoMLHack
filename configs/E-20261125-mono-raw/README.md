---
id: E-20261125-mono-raw
hypothesis: H-058     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-25
baseline: E-20261114-nn-history
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261125-mono-raw

## Гипотеза

Измеряем качество моно-трансформера с отдельными токенами событий истории. Общее описание в `HYPOTHESES.md` (H-058).

## Что меняется

Трансформер принимает токены пользователя, событий истории и кандидатов. Обучаем на полных лентах с seed 42 и бюджетом 5 000 шагов. На полном val считаем NDCG по последним весам EMA с FP32-инференсом.

## Критерий успеха

Получить конечные скоры для всех кандидатов val и зафиксировать контроль для эксперимента с памятью. Сравнение с исходной NN служит ориентиром, поскольку бюджеты обучения различаются.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
