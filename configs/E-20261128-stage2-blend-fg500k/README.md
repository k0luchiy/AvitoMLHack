---
id: E-20261128-stage2-blend-fg500k
hypothesis: H-076
status: draft
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-blend-top3-feedgraph500k
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261128-stage2-blend-fg500k

## Гипотеза

H-076 — финальная система. Новый бленд `blend-top3 + feedgraph500k` дал **0.38527**;
вторая ступень H-027 (5-fold OOF на val) поверх него должна добавить ещё немного,
как это было с `blend-top3` (+0.00119).

## Что меняется

Только база второй ступени: `cv.init_from` = `E-20261128-blend-top3-feedgraph500k`
(вместо `E-20261124-blend-top3`). Фолды, seed, модель и 400 раундов — как у
`E-20261125-stage2-top3-400`.

## Критерий успеха (до запуска)

- Δ ≥ +0.001 к 0.38527 с нижней границей 95% CI > 0;
- NDCG@30 не проседает; сегменты `n_pos=1` и `101–300` без регресса.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
