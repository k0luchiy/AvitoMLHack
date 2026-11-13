---
id: E-20261113-lgb-item-stats-s2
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

# E-20261113-lgb-item-stats-s2

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Вариант (б): item-stats с другим seed — участник усреднения по seed. Заодно показывает разброс item-stats
между seed, нужный для чтения H-019 (там seed 7 тоже дал +0.0015 к item-stats seed 42).

## Что меняется

Только seed: `experiment.seed=7` (выбор 40 негативов на ленту) и `model.params.seed=7` (бэггинг, feature_fraction).
Конфиг, признаки, строки — как у `E-20261113-lgb-item-stats` (seed 42).

## Критерий успеха

Это не проверка нового фактора: ожидаем Δ к item-stats ≈ 0 (CI включает 0). Решение по H-018 (б) принимается
экспериментом-смесью «item-stats seed 42 + seed 7», а здесь — inconclusive при |Δ| в пределах шума;
если |Δ| значимо отличается от 0 — разброс seed больше, чем считали, и это записывается в «Выводы».

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
