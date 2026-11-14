---
id: E-20261114-cb-covis-long
hypothesis: H-008     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261114-cb-covis
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261114-cb-covis-long

## Гипотеза

H-008 — Смешивание бустингов разных семейств (CatBoost YetiRank на тех же признаках) (общее описание — в `HYPOTHESES.md`).
Недообучен ли CatBoost YetiRank с `cf1`: у `E-20261114-cb-covis` лучший шаг 1400 из 1500, val ещё рос.

## Что меняется

Только `model.num_boost_round`: 3000 вместо 1500 (lr 0.1, depth 8 — как были). Раннер оценивает усечённые модели каждые 100 деревьев и берёт лучшую по val, как у всех экспериментов.

## Критерий успеха

Δ к `E-20261114-cb-covis` с нижней границей 95% CI > 0 — accepted, модель заменяет `cb-covis` в смеси (новая смесь — отдельный эксперимент). CI включает 0 — inconclusive; лучший шаг ≤ 1500 — 1500 деревьев хватало.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
