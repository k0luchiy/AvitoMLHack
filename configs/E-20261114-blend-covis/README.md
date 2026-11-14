---
id: E-20261114-blend-covis
hypothesis: H-018     # from HYPOTHESES.md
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

# E-20261114-blend-covis

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Смесь без ничьих (z-скоры в ленте, равные веса) моделей с признаками `cf1`. Старые модели без `cf1` в смесь не берём: разведка на val показала, что любая их комбинация с `E-20261114-lgb-covis` не выше 0.3771 (сама модель 0.3771).

## Что меняется

Равные веса четырёх участников: `lgb-covis`, `lgb-covis-s2` (seed), `lgb-covis-unbiased` (позиционная поправка), `cb-covis` (CatBoost). Ничего не подбирается на val.

## Критерий успеха

Δ к `E-20261114-lgb-covis` ≥ +0.001 и нижняя граница 95% CI > 0 — accepted (смесь становится основным сабмитом); CI > 0, но Δ < +0.001 — accepted как малый эффект; CI включает 0 — inconclusive.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
