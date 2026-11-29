---
id: E-20261128-nn-decoupled-v1
hypothesis: H-077
status: done
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-rich
decision: accepted
public_ndcg: null
val_ndcg: 0.38602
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
_Обновлено автоматически: 2026-11-30T00:39:45, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261128-nn-decoupled-v1`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38602** |
| val NDCG@10 | 0.26405 |
| val NDCG@30 | 0.33188 |
| лучший шаг | 270000 |
| train: лент / строк | 9,504,793 / 740,751,892 |
| признаков | 26 |
| время обучения, с | 59050 |

Срезы val NDCG:

- feed_size: 5-20: 0.5858 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4287 (3286), recall@30 0.970, miss@30 139, 51-100: 0.3478 (3138), recall@30 0.722, miss@30 1348, 101-300: 0.2808 (5306), recall@30 0.416, miss@30 6099
- history: 0: 0.3672 (194), recall@30 0.705, miss@30 75, 1-63: 0.3978 (1760), recall@30 0.749, miss@30 659, 64-255: 0.3884 (8293), recall@30 0.716, miss@30 4525, 256: 0.3772 (4176), recall@30 0.710, miss@30 2327
- n_pos_bin: 1: 0.3810 (10742), recall@30 0.758, miss@30 2599, 2: 0.3830 (2217), recall@30 0.652, miss@30 1544, 3: 0.3974 (726), recall@30 0.558, miss@30 963, 4+: 0.4564 (738), recall@30 0.487, miss@30 2480
<!-- results:end -->

## Выводы и решение

Перезапуск `decoupled-v1-long` завершён: **0.38602** @270k — новый лучший одиночный
результат проекта (прошлый запуск до таймаута имел 0.38517 @210k). Критерий H-077
«одиночно ≥ 0.381» выполнен, решение `accepted`. Проверить вклад в ансамбль с GBDT
и FeedGraph — отдельная задача.
