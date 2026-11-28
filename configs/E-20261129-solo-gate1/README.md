---
id: E-20261129-solo-gate1
hypothesis: H-078
status: running
owner: k0luchiy
created: 2026-11-29
baseline: E-20261127-nn-feed-graph-500k
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Первый запуск (`21029779`/`21029780`) был убит по **10-часовому лимиту Slurm** на 70k из 200k
(`State=TIMEOUT`, не падение). Лучший val NDCG на 70k: **0.38374**, кривая ещё росла.
Модель не сохранилась: чекпоинт пишется только в `finish`, поэтому run перезапущен
(`21030538`) с лимитом 32 часа. После завершения здесь будут итоговые цифры.
