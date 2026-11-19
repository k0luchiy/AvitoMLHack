---
id: E-20261119-blend-covis-kumo
hypothesis: H-039     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-19
baseline: E-20261114-blend-covis
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261119-blend-covis-kumo

## Гипотеза

H-039 — Kumo Relational (NVIDIA): in-context модель с контекстом из val как участник смеси (общее описание — в `HYPOTHESES.md`).
Пункт (б) гипотезы: добавляет ли скор Kumo Relational прирост смеси `blend-covis`. По этому эксперименту принимается решение по H-039.

## Что меняется

Смесь `blend-covis` (`lgb-covis`, `lgb-covis-s2`, `lgb-covis-unbiased`, `cb-covis`) + скор `E-20261119-kumo-icl` пятым участником: z-скоры внутри ленты, равные веса (доля Kumo 1/5). Веса не подбираются.

## Критерий успеха

Δ полного val NDCG ≥ **+0.001** к `E-20261114-blend-covis`, нижняя граница 95% CI парного бутстрепа > 0. Иначе — `rejected`, без подбора весов, числа наборов и размера контекста. Срезы (размер ленты, длина истории) смотреть дополнительно.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
