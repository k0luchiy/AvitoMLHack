---
id: E-20261115-lgb-covis-user-cat
hypothesis: H-012     # from HYPOTHESES.md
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

# E-20261115-lgb-covis-user-cat

## Гипотеза

H-012 — Статистики «пользователь × категория» по показам train (общее описание — в `HYPOTHESES.md`).
Дают ли статистики пользователя по категориям из его собственных показов train (в том числе без клика) прирост
поверх совместных просмотров.

## Что меняется

- `data.user_cat_stats=True` (#60): `uc_n`, `uc_ctr`, `uc_lift`, `uc_share`, `u_n`; ранг и отклонение в ленте для `uc_ctr`, `uc_lift`.
- Holdout как у item-статистик: строки train 17–19.09 — показы до 15.09, val/test — весь train.
- Строки, модель и параметры — как у `E-20261114-lgb-covis`.
- Диагностика (24 шарда): +0.0016 [−0.0008, +0.0039]; покрытие строк train 21%, val 26%.

## Критерий успеха

Δ к `E-20261114-lgb-covis` ≥ +0.001 и нижняя граница 95% CI > 0 — accepted (признаки добавляются участникам смеси —
отдельные эксперименты); CI > 0, но Δ < +0.001 — accepted как малый эффект; CI включает 0 — inconclusive; CI < 0 — rejected.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
