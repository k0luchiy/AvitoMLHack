---
id: E-20261129-solo-gate1
hypothesis: H-078
status: done
owner: k0luchiy
created: 2026-11-29
baseline: E-20261127-nn-feed-graph-500k
decision: inconclusive
public_ndcg: null
val_ndcg: 0.38384
delta: 0.00016
delta_ci95: [-0.00247, 0.00272]
---

# E-20261129-solo-gate1

## Гипотеза

H-078 (Gate 1): базовая абляция `SoloTransformerRanker` (`arch="solo_transformer"`,
`UserCandFusion`, `DynamicIntentRouter` K=12, `EventConditionedCrossLayer`, `DualScaleSetLayer` +
`SetNorm`, disentangled `AgingAwareTabularEncoder` + `coverage_gate`) на окне `17–19.09`
за 200k шагов с `listwise_softmax` и `hybrid_hstu=False`.

## Что меняется

- `data`: `train_from="2026-09-17"`, `item_stats=True`, `item_stats_until="2026-09-15"`, `extra_feature_versions=["cf1"]`;
- `nn`: `arch="solo_transformer"`, `width=256`, `heads=8`, `enc_layers=2`, `cross_layers=2`,
  `set_layers=3`, `num_intents=12`, `hybrid_hstu=False`, `loss="listwise_softmax"`,
  `tabular_columns=MONO_TABULAR_COLUMNS`, `cf_dropout=0.35`, `it_dropout=0.20`, `empty_hist_prob=0.04`,
  `hist_event_dropout=0.10`, `aux_content_weight=0.2`, `attention_budget=2_000_000`, `max_steps=100000`.

## Критерий успеха

- Превзойти `FeedGraph 100k` (`0.37867`) и выйти в ориентир `≥ 0.382` за 200k шагов без просадки на `history=0`;
- улучшение на срезах `history=0` и `101-300`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-29T13:41:59, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261129-solo-gate1`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38384** |
| val NDCG@10 | 0.26025 |
| val NDCG@30 | 0.32873 |
| лучший шаг | 70000 |
| train: лент / строк | 7,521,430 / 586,192,342 |
| признаков | 26 |
| время обучения, с | 56557 |
| Δ к `E-20261127-nn-feed-graph-500k` (95% CI) | +0.00016 [-0.00247, +0.00272] |

Срезы val NDCG:

- feed_size: 5-20: 0.5870 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4256 (3286), recall@30 0.966, miss@30 154, 51-100: 0.3431 (3138), recall@30 0.718, miss@30 1369, 101-300: 0.2789 (5306), recall@30 0.408, miss@30 6164
- history: 0: 0.3583 (194), recall@30 0.731, miss@30 69, 1-63: 0.3941 (1760), recall@30 0.743, miss@30 672, 64-255: 0.3863 (8293), recall@30 0.712, miss@30 4574, 256: 0.3759 (4176), recall@30 0.702, miss@30 2372
- n_pos_bin: 1: 0.3790 (10742), recall@30 0.754, miss@30 2641, 2: 0.3818 (2217), recall@30 0.645, miss@30 1573, 3: 0.3951 (726), recall@30 0.549, miss@30 982, 4+: 0.4493 (738), recall@30 0.479, miss@30 2491
<!-- results:end -->

## Выводы и решение

Итог: **0.38384** @70k, Δ к `fg500k` +0.00016 [−0.00247, +0.00272]; критерий H-078
≥ 0.385 не достигнут. gate2 (0.38418) лучше, поэтому базой для finetune выбран gate2.
