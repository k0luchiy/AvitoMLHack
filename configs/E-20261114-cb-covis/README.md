---
id: E-20261114-cb-covis
hypothesis: H-008     # from HYPOTHESES.md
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

# E-20261114-cb-covis

## Гипотеза

H-008 — Смешивание бустингов разных семейств (CatBoost YetiRank на тех же признаках) (общее описание — в `HYPOTHESES.md`).
CatBoost YetiRank (H-008) на тех же признаках с `cf1`: другое семейство бустинга для смеси.

## Что меняется

Модель — `configs/_base_/catboost.py` (YetiRank, 1500 деревьев, depth 8), как `E-20261114-cb-yetirank`; признаки и строки — как у `E-20261114-lgb-covis`.

## Критерий успеха

Это участник смеси `E-20261114-blend-covis`. Отдельно: Δ к `E-20261114-lgb-covis` с CI > 0 — accepted; CI включает 0 — inconclusive (решение по нему принимается в смеси); CI < 0 — rejected, в смесь не идёт.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
