---
id: E-20261113-lgb-position-unbiased-s2
hypothesis: H-019     # from HYPOTHESES.md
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

# E-20261113-lgb-position-unbiased-s2

## Гипотеза

H-019 — Позиционное смещение в функции потерь (unbiased LambdaRank), а не признаком (общее описание — в `HYPOTHESES.md`).
Повтор `E-20261113-lgb-position-unbiased` (+0.0012, CI включает 0) с другим seed: устойчив ли прирост
unbiased LambdaRank к случайности сэмплинга негативов и бэггинга.

## Что меняется

Конфиг родителя `E-20261113-lgb-position-unbiased` (`model.position_max=100`), меняются только seed:
`experiment.seed=7` (выбор 40 негативов на ленту) и `model.params.seed=7` (бэггинг, feature_fraction).
Сравнение — с `E-20261113-lgb-item-stats` (seed 42), как у родителя.

## Критерий успеха

H-019 подтверждается, если и здесь Δ к item-stats > 0 (при обоих seed прирост одного знака); принимаем при
Δ ≥ +0.002 и нижней границе 95% CI > 0. Δ ≤ 0 — прирост родителя считаем шумом seed (rejected/inconclusive).
Независимо от решения модель — кандидат в участники смеси H-018 (отдельным экспериментом).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
