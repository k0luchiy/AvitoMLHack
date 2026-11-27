---
id: E-20261128-nn-feed-graph-v2-tabnorm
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

# E-20261128-nn-feed-graph-v2-tabnorm

## Гипотеза

H-073 — `Feed-Graph v2`, первый фактор. В 500k-графе табличная ветка — сырой
`nn.Linear` на `it_n` до 1e5, `cf_sum` до 1e3 и `it_pos_mean` до 300 без нормализации
и без явной маски пропусков. Замена на **signed log1p + missing-mask + zero-init MLP**
должна дать более устойчивое и точное использование `it_*`/`cf_*`, особенно на крупных
лентах, где текущая модель проигрывала GBDT.

## Что меняется

Только табличная ветка: `nn.tabular_norm="log1p"`; ширина, число слоёв, `pointwise`,
данные, seed и окно — как у `E-20261127-nn-feed-graph-500k`. Бюджет 300k шагов
(500k-граф лучший на 325k; 300k ≈ его рабочая точка, ~5 ч на A100).

## Критерий успеха (до запуска)

- Δ полного val NDCG ≥ **+0.001** к 500k-графу (0.38368) с нижней границей 95% CI > 0;
- сокращение/устранение просадки на `feed_size=101–300` (у 500k там 0.00000 к `blend-top3`);
- solo ≥ 0.38368; смесь 0.5×`blend-top3` + 0.5×v2 ≥ 0.38527.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
