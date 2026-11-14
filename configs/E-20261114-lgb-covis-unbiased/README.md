---
id: E-20261114-lgb-covis-unbiased
hypothesis: H-019     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261114-lgb-covis
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261114-lgb-covis-unbiased

## Гипотеза

H-019 — Позиционное смещение в функции потерь (unbiased LambdaRank), а не признаком (общее описание — в `HYPOTHESES.md`).
Позиционная поправка в функции потерь (H-019) на признаках с `cf1`: модель другого вида ошибок для смеси.

## Что меняется

`model.position_max=100` (unbiased LambdaRank по `pos` train, как `E-20261113-lgb-position-unbiased`); `pos` не признак и на val/test не читается. Остальное — как у `E-20261114-lgb-covis`.

## Критерий успеха

Это участник смеси `E-20261114-blend-covis`. Отдельно: Δ к `E-20261114-lgb-covis` с CI > 0 — accepted; CI включает 0 — inconclusive (решение по нему принимается в смеси); CI < 0 — rejected, в смесь не идёт.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
