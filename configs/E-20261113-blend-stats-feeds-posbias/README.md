---
id: E-20261113-blend-stats-feeds-posbias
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

# E-20261113-blend-stats-feeds-posbias

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Добавление в смесь модели с другими градиентами: unbiased LambdaRank (`E-20261113-lgb-position-unbiased`,
H-019, inconclusive одиночно, +0.0012) к паре item-stats + more-feeds (`E-20261113-blend-stats-feeds`, 0.3730).

## Что меняется

Ничего не обучается: среднее z-скоров внутри ленты трёх готовых запусков с равными весами — item-stats,
more-feeds, position-unbiased. Состав выбран до запуска по принципу «все одиночные модели серии с Δ ≥ 0 к item-stats
на тех же признаках v1»; результат H-020 в выборе не участвовал.

## Критерий успеха

Принимаем, если Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.0015 с нижней границей 95% CI > 0
**и** смесь не хуже пары `E-20261113-blend-stats-feeds` (0.3730) — сравнение с парой считается тем же бутстрепом
и записывается в «Выводы». Если добавка третьего участника не даёт Δ > 0 к паре — inconclusive.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
