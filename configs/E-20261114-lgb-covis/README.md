---
id: E-20261114-lgb-covis
hypothesis: H-023     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261114-lgb-covis

## Гипотеза

H-023 — Совместные просмотры из историй train (коллаборативные признаки кандидата) (общее описание — в `HYPOTHESES.md`).
Проверяем, дают ли совместные просмотры кандидата с товарами истории ленты (по историям всех
пользователей train, без меток) прирост к бустингу с item-статистиками на полном val.

## Что меняется

- Подклеена версия признаков `cf1` (`src/avito_rank/features/covis.py`, `tools/build_covis.py`):
  `cf_sum`, `cf_rec` (вес 0.98^индекс в истории), `cf_max`, `cf_nh` (число товаров истории с ненулевым
  значением), `cf_own` (кандидат есть в более старой истории этого же пользователя), плюс ранг и
  отклонение от среднего в ленте для `cf_sum` и `cf_max`.
- Holdout как у item-статистик: строки train 17–19.09 видят пары из лент до 15.09, val/test — пары всего train.
  Сам пользователь из соседей исключён; `user_id = 0` и `item_id = 0` не используются.
- Строки, модель и параметры — как у `E-20261113-lgb-item-stats` (170 шардов, окно 17–19.09, 40 негативов).
- Отличие от диагностики (+0.0039 в маленьком обучении): там `user_id = 0` не исключался; покрытие строк val
  у `cf1` — 21.0% против 25.7%.

## Критерий успеха

Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.003 и нижняя граница 95% CI парного бутстрепа > 0 — принимаем. CI > 0, но Δ < +0.003 — принимаем как меньший, чем ожидали, эффект. CI включает 0 — неоднозначно/отклоняем.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
