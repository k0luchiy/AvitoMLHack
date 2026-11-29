---
id: E-20261128-nn-decoupled-v1
hypothesis: H-077
status: running
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-rich
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261128-nn-decoupled-v1

## Гипотеза

H-077 — ортогональный 3-стадийный `DecoupledTransformerRanker` (`HistoryEncoder([U|H])` →
`Cross-Attn(C→[U|H])` + `SoftPairPooling` → `Set-Attn(C↔C)`, без `CATEGORY`-хабов) на тех же
`tabular` + `PLE-16` входах, что и `FeedGraph v2-rich`, даст сильную модель с иной структурой
ошибок для 3-стороннего ансамбля `blend-top3 + FeedGraph v2+ + Decoupled`.

## Что меняется

- `nn.arch="decoupled"`, `width=192`, `heads=6`, `enc_layers=2`, `cross_layers=2`, `set_layers=2`;
- `SoftPairPooling` (`pair_metrics=4`, `pair_proj_dim=48`, `pair_gates=4`);
- те же `tabular` (`log1p`, `collab_row_dropout=0.2`) и `use_numeric_ple=True` (`PLE-16` + 10-scalar skip);
- `lr=5e-4`, `weight_decay=0.05`, `warmup=2000`, `EMA=0.9995`, `attention_budget=2_000_000`, 300k шагов (batch 32).

## Критерий успеха

- Одиночно val NDCG ≥ **0.381**;
- 3-сторонний бленд `blend-top3 + FeedGraph v2+ + Decoupled` превосходит **0.38527** (Δ ≥ +0.001, 95% CI > 0).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Первый запуск (`21029778`) был убит по 10-часовому лимиту на 210k/300k, best **0.38517**
на последнем шаге (кривая ещё росла). Он стартовал до появления чекпоинтов, поэтому
веса потерялись. Перезапущен как `decoupled-v1-long` (`21031144`) с лимитом 32 ч и
`save_every=10000`: 300k при ~0.17 с/шаг занимает ~14 ч, чекпоинты будут в
`runs/<id>/checkpoints/`.
