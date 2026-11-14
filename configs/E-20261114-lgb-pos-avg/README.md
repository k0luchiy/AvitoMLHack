---
id: E-20261114-lgb-pos-avg
hypothesis: H-007     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261114-lgb-pos-avg

## Гипотеза

H-007 — Усреднение предсказаний по нескольким значениям `pos` на инференсе (общее описание — в `HYPOTHESES.md`).
Честная проверка находки из разбора H-002: модель с позицией показа как признаком, усреднённая на инференсе по
нескольким позициям, обгоняла модель без `pos` (+0.0014 на v1), но набор позиций и сам вывод были получены на
том же val. Здесь набор зафиксирован заранее, а база — текущая `E-20261113-lgb-item-stats` (с item-статистиками).

## Что меняется

- `data.pos_feature=True`: реальный `pos` строк train — признак (128 признаков вместо 127).
- `data.pos_inference_value=[0, 10, 20, 40, 63, 100]`: на val (и в `tools/predict.py`) модель оценивается с каждой
  константой, скоры усредняются (PR #42). Выбор шага — по усреднённому скору на полном val.
- Данные, остальные признаки, параметры LightGBM — как у baseline. Реальный `pos` на val/test не читается.

## Критерий успеха

Принять: Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.001 и нижняя граница 95% CI парного бутстрепа > 0.
Отклонить: верхняя граница CI < 0. Иначе — неоднозначно. Если одиночная модель не примется, но Δ ≥ 0, отдельно
решим про смесь (не в этом эксперименте).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
