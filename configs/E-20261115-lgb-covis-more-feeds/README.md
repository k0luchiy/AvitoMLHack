---
id: E-20261115-lgb-covis-more-feeds
hypothesis: H-009     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-15
baseline: E-20261114-lgb-covis
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261115-lgb-covis-more-feeds

## Гипотеза

H-009 — Больше train-лент (40 → 120+ шардов) (общее описание — в `HYPOTHESES.md`).
Даёт ли вдвое больше лент прирост поверх совместных просмотров. Для item-stats `E-20261113-lgb-more-feeds`
(340 шардов, 12 негативов) дал +0.0011 [−0.0009, +0.0032] и сдвинул лучший шаг с 300 на 900.

## Что меняется

Только строки: `data.train_files=340` (вместо 170) и `data.neg_per_feed=12` (вместо 40) — та же схема, что у
`E-20261113-lgb-more-feeds`. Признаки, окно 17–19.09, параметры — как у `E-20261114-lgb-covis`; `cf1` достроен до
340 шардов без изменения уже собранных (#58).

## Критерий успеха

Δ к `E-20261114-lgb-covis` с нижней границей 95% CI > 0 — accepted, участники смеси `blend-covis` переобучаются на
340 шардах (отдельные эксперименты). CI включает 0 — inconclusive: схема на 170 шардах остаётся основной.
CI < 0 — rejected.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
