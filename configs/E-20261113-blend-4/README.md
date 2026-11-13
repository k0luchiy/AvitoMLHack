---
id: E-20261113-blend-4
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

# E-20261113-blend-4

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Даёт ли второй seed unbiased LambdaRank (`E-20261113-lgb-position-unbiased-s2`) добавку к смеси трёх моделей
`E-20261113-blend-stats-feeds-posbias` (0.37422).

## Что меняется

Ничего не обучается: среднее z-скоров внутри ленты четырёх готовых запусков с равными весами (по 0.25) —
item-stats, more-feeds, position-unbiased (seed 42), position-unbiased-s2 (seed 7). Веса не подбираются; у
unbiased LambdaRank в сумме вес 0.5 — это следствие равных весов, а не выбор по val.

## Критерий успеха

Главное сравнение — с трёхмодельной смесью `E-20261113-blend-stats-feeds-posbias` (тем же бутстрепом, в «Выводах»):
принимаем, если Δ > 0 и нижняя граница 95% CI > 0; Δ > 0 с CI через 0 — inconclusive (выбираем смесь проще, три
модели); Δ < 0 — rejected. К item-stats (baseline конфига) — для таблицы.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
