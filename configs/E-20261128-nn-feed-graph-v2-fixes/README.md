---
id: E-20261128-nn-feed-graph-v2-fixes
hypothesis: H-073
status: draft
owner: k0luchiy
created: 2026-11-28
baseline: E-20261127-nn-feed-graph-500k
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261128-nn-feed-graph-v2-fixes

## Гипотеза

H-073 — Шаг A (`v2-tabnorm` + критические фиксы): исправление `_one_hot` для неизвестных
категорий (`< 0`), выравнивание масштабов инициализации (`item`/`user` `bias=False`, `std=0.25`;
`Embedding` `std=0.05`), включение `attention_budget=1_000_000`, `EMA=0.9995` (с отбором лучшего
шага по val NDCG) и `no_decay` + `betas=(0.9, 0.98)` поверх `tabular_norm="log1p"` должно
устранить деградацию `history=0` (`0.3587` в `500k`) и обойти `500k`-граф на 300k шагов.

## Что меняется

Наследует `E-20261128-nn-feed-graph-v2-tabnorm` (`128/3/4`, `tabular_norm="log1p"`, 300k шагов)
и включает `nn.fix_init=True` вместе с активными для v2+ практиками `training/nn.py`
(`EMA=0.9995`, `no_decay`, `betas=(0.9, 0.98)`, `attention_budget=1_000_000`).

## Критерий успеха

- Δ полного val NDCG ≥ **+0.001** к `E-20261127-nn-feed-graph-500k` (`0.38368`) с 95% CI > 0;
- восстановление среза `history=0` (выше `0.3587` без просадки на `101-300`).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
