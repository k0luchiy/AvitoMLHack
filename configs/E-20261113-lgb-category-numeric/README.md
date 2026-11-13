---
id: E-20261113-lgb-category-numeric
hypothesis: H-004     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261113-lgb-category-numeric — `category_id` числом, без категориальных сплитов

## Гипотеза

H-004 — `category_id` как категориальный признак переносит особенности train в val (общее описание — в `HYPOTHESES.md`).

`category_id` — главный признак всех моделей (14–17% gain), и у модели на train, и у моделей на val
(`E-20261113-lgb-val-cv`, `E-20261113-lgb-val-cv-stack`), где он, судя по всему, переобучался. Категориальные
сплиты LightGBM позволяют выделить любое подмножество из 53 категорий в одном узле — это гибко, но легко
запоминает приоры конкретной выборки. Если вклад категории в train — артефакт порядка показа, то при более
грубом использовании val не просядет (или вырастет), а риск на private уменьшится.

## Что меняется

- `model.categorical=[]`: `category_id` остаётся признаком, но числом (обычные пороговые сплиты по кодам).
- Остальное как в `E-20261113-lgb-item-stats`. Признаки о категории относительно истории и ленты
  (`cat_*`, `cat_share_feed`, `h_max_samecat`) не меняются.

## Критерий успеха

По H-004 ожидаем ~0 на val. Принять (как более устойчивый вариант), если 95% CI Δ к `E-20261113-lgb-item-stats`
не ниже −0.001; отклонить, если CI целиком ниже 0 и Δ < −0.001; иначе неоднозначно.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
