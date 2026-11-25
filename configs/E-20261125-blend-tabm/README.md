---
id: E-20261125-blend-tabm
hypothesis: H-064
status: draft
owner: k0luchiy
created: 2026-11-25
baseline: E-20261124-blend-top3
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261125-blend-tabm

## Гипотеза

H-064 — TabM добавляет непохожее на GBDT семейство. Одиночно TabM дал **0.37507**,
within-feed Spearman с `lgb-covis-full` — **0.922** (медиана 0.939), то есть модель
действительно другая, а не копия деревьев.

## Что меняется

Смесь четырёх участников с равными весами, z-скоры внутри ленты:
`lgb-item-stats-full`, `lgb-covis-full`, `cb-covis-full`, `tabm-listwise`.
Контроль — `E-20261124-blend-top3` (те же три GBDT без TabM); разница изолирует вклад TabM
(цены пересчёта весов нет — состав зафиксирован до запуска).

## Критерий успеха (до запуска)

- Δ полного val NDCG к `E-20261124-blend-top3` ≥ **+0.002**, нижняя граница парного
  95% CI по лентам > 0;
- сегменты `n_pos=1` и `feed_size=101-300` не проседают (H-055);
- если Δ < +0.001 или CI через 0 — TabM остаётся диагностикой, в финальную смесь не идёт.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
