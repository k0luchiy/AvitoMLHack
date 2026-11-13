---
id: E-20261113-blend-item-stats-seeds
hypothesis: H-018     # from HYPOTHESES.md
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

# E-20261113-blend-item-stats-seeds

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Вариант (б): усреднение одной и той же модели по seed (item-stats, seed 42 и 7).

## Что меняется

Ничего не обучается: среднее z-скоров внутри ленты `E-20261113-lgb-item-stats` и `E-20261113-lgb-item-stats-s2`, равные веса.

## Критерий успеха

Принимаем, если Δ к item-stats (seed 42) ≥ +0.0015 и нижняя граница 95% CI > 0 (порог из H-018). Иначе
inconclusive; Δ < 0 с CI ниже 0 — rejected.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
