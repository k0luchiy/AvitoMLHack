---
id: E-20261114-lgb-covis-s2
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

# E-20261114-lgb-covis-s2

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Проверяем, даёт ли усреднение по seed прирост поверх модели с `cf1` (как `E-20261113-lgb-item-stats-s2` для item-stats).

## Что меняется

Только seed LightGBM: 7 вместо 1 (бэггинг и выбор признаков). Признаки, строки, параметры — как у `E-20261114-lgb-covis`.

## Критерий успеха

Это участник смеси `E-20261114-blend-covis`. Отдельно: Δ к `E-20261114-lgb-covis` с CI > 0 — accepted; CI включает 0 — inconclusive (решение по нему принимается в смеси); CI < 0 — rejected, в смесь не идёт.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
