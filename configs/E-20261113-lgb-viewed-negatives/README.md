---
id: E-20261113-lgb-viewed-negatives
hypothesis: H-020     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261113-lgb-viewed-negatives

## Гипотеза

H-020 — Негативы только из просмотренной части ленты (общее описание — в `HYPOTHESES.md`).
В train метка 0 у строк намного ниже последнего клика означает скорее «не увидел», чем «не понравилось»
(40% негативов лежат ниже последнего клика). В val/test порядок случайный, поэтому такие негативы учат модель
порядку прод-ранкера. Проверяем, лучше ли учиться на негативах только из просмотренной части ленты.

## Что меняется

Только `data.neg_viewed_margin=10`: негативы train выбираются среди строк с `pos ≤ позиция последнего клика + 10`,
тот же лимит 40 на ленту, недобор не добирается. Ленты, признаки (контекст — по полной ленте), модель — как у
`E-20261113-lgb-item-stats`. Код: `src/avito_rank/features/tabular.py` (`_load_shard`).

## Критерий успеха

Принимаем, если Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.0015 и нижняя граница 95% CI парного
бутстрепа > 0; дополнительно смотрим срез длинных лент (101–300), где таких негативов больше всего.
Δ < 0 с CI ниже 0 — rejected; иначе inconclusive.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
