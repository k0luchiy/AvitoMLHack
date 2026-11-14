---
id: E-20261114-blend-4-cb
hypothesis: H-008     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-blend-stats-feeds-posbias
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261114-blend-4-cb

## Гипотеза

H-008 — Смешивание бустингов разных семейств (CatBoost YetiRank на тех же признаках) (общее описание — в `HYPOTHESES.md`).
Основная проверка H-008: даёт ли второе семейство бустинга (CatBoost YetiRank) прирост в смеси с принятой
трёхмодельной смесью LightGBM, потому что ошибается иначе, чем LightGBM на тех же признаках.

## Что меняется

Состав смеси: три участника `E-20261113-blend-stats-feeds-posbias` + `E-20261114-cb-yetirank`, равные веса 0.25
(среднее внутрилентовых z-скоров, `training/blend.py`). Веса по val не подбираются. Состав зафиксирован
до окончания обучения CatBoost.

## Критерий успеха

Принять: Δ полного val NDCG к `E-20261113-blend-stats-feeds-posbias` ≥ +0.001 и нижняя граница 95% CI
парного бутстрепа > 0. Отклонить: верхняя граница CI < 0. Иначе — неоднозначно.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
