---
id: E-20261130-blend-decoupled-lambda
hypothesis: H-076
status: done
owner: k0luchiy
created: 2026-11-30
baseline: E-20261128-blend-top3-feedgraph500k
decision: accepted
public_ndcg: null
val_ndcg: 0.38838
delta: 0.00311
delta_ci95: [0.00141, 0.00499]
---

# E-20261130-blend-decoupled-lambda

## Гипотеза

H-076 — Новый бленд с лучшим одиночным `Decoupled` (LambdaNDCG, 0.38765).

## Что меняется

Фиксированные веса до запуска: **0.4 GBDT (`blend-top3`) + 0.4 `decoupled-lambda` (0.38765 @290k)
+ 0.2 `decoupled-v1` (0.38602 @270k)**. Никакого подбора весов на val.

## Критерий успеха (до запуска)

- val NDCG > **0.38626** (текущий лучший point estimate) и > 0.38527 (принятый бленд);
- Δ к `E-20261128-blend-top3-feedgraph500k` с нижней границей 95% CI > 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T03:41:24, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261130-blend-decoupled-lambda`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38838** |
| val NDCG@10 | 0.26786 |
| val NDCG@30 | 0.33450 |
| участники смеси (веса) | `E-20261124-blend-top3` (0.4), `E-20261129-decoupled-lambda-ndcg` (0.4), `E-20261128-nn-decoupled-v1` (0.2) |
| Δ к `E-20261128-blend-top3-feedgraph500k` (95% CI) | +0.00311 [+0.00141, +0.00499] |

Срезы val NDCG:

- feed_size: 5-20: 0.5874 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4297 (3286), recall@30 0.972, miss@30 129, 51-100: 0.3500 (3138), recall@30 0.729, miss@30 1325, 101-300: 0.2845 (5306), recall@30 0.414, miss@30 6060
- history: 0: 0.3739 (194), recall@30 0.716, miss@30 71, 1-63: 0.4023 (1760), recall@30 0.751, miss@30 654, 64-255: 0.3906 (8293), recall@30 0.717, miss@30 4471, 256: 0.3787 (4176), recall@30 0.710, miss@30 2318
- n_pos_bin: 1: 0.3843 (10742), recall@30 0.760, miss@30 2583, 2: 0.3821 (2217), recall@30 0.649, miss@30 1557, 3: 0.3993 (726), recall@30 0.564, miss@30 950, 4+: 0.4554 (738), recall@30 0.497, miss@30 2424
<!-- results:end -->

## Выводы и решение

Принято: **0.38838**, Δ к прежнему лучшему бленду **+0.00311**
[+0.00141, +0.00499] — новый лучший результат системы. `decoupled-lambda` (0.38765)
и `decoupled-v1` (0.38602) оказались сильно ортогональны GBDT. Stage2 поверх этого
бленда запущен отдельным экспериментом `E-20261130-stage2-decoupled-lambda`.
