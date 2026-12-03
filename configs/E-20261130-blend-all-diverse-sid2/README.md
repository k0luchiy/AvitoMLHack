---
id: E-20261130-blend-all-diverse-sid2
hypothesis: H-076
status: done
owner: k0luchiy
created: 2026-11-30
baseline: E-20261130-blend-all-diverse
decision: inconclusive
public_ndcg: 0.38236       # public LB
val_ndcg: 0.39216
delta: 0.00017
delta_ci95: [-0.00017, 0.00052]
---

# E-20261130-blend-all-diverse-sid2

## Гипотеза

H-076 / H-079 — диагностика показала, что `lgb-covis-sid2` даёт +0.00411 на холодных лентах (`cold_frac ≥ 0.5`) и +0.03384 на `cold_frac ≥ 0.7`. Проверяем, улучшает ли замена половины GBDT-якоря (`0.05 blend-top3 + 0.05 sid2`) общий и холодный val NDCG в бленде `all-diverse`.

## Что меняется

От `E-20261130-blend-all-diverse`: вместо 10% `blend-top3` берём 5% `blend-top3` + 5% `E-20261130-lgb-covis-sid2`.

## Критерий успеха (до запуска)

- Δ полного val NDCG ≥ 0 к `E-20261130-blend-all-diverse` (0.39199) и рост на срезе `cold_frac ≥ 0.5`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T23:50:30, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261130-blend-all-diverse-sid2`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.39216** |
| val NDCG@10 | 0.27238 |
| val NDCG@30 | 0.33925 |
| участники смеси (веса) | `E-20261130-solo-finetune-v2` (0.45), `E-20261129-solo-pretrain` (0.1), `E-20261129-decoupled-lambda-ndcg` (0.18), `E-20261128-nn-decoupled-v1` (0.07), `E-20261128-nn-feed-graph-h074-fast-finetune` (0.1), `E-20261124-blend-top3` (0.05), `E-20261130-lgb-covis-sid2` (0.05) |
| Δ к `E-20261130-blend-all-diverse` (95% CI) | +0.00017 [-0.00017, +0.00052] |

Срезы val NDCG:

- feed_size: 5-20: 0.5972 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4326 (3286), recall@30 0.970, miss@30 133, 51-100: 0.3532 (3138), recall@30 0.736, miss@30 1288, 101-300: 0.2861 (5306), recall@30 0.426, miss@30 5992
- history: 0: 0.3632 (194), recall@30 0.723, miss@30 70, 1-63: 0.4035 (1760), recall@30 0.758, miss@30 636, 64-255: 0.3947 (8293), recall@30 0.722, miss@30 4422, 256: 0.3837 (4176), recall@30 0.716, miss@30 2285
- n_pos_bin: 1: 0.3883 (10742), recall@30 0.765, miss@30 2525, 2: 0.3853 (2217), recall@30 0.657, miss@30 1521, 3: 0.4027 (726), recall@30 0.565, miss@30 948, 4+: 0.4586 (738), recall@30 0.500, miss@30 2419
<!-- results:end -->

## Выводы и решение

Завершено: **0.39216** — лучший чистый линейный бленд без обучения на val. Δ к `blend-all-diverse` **+0.00017** [−0.00017, +0.00052], а к `solo-finetune-v2` **+0.00120** [−0.00008, +0.00241] (`p<=0 = 0.031`).
Замена половины GBDT-якоря на `lgb-covis-sid2` подняла `NDCG@10` до **0.27238**, `NDCG@30` до **0.33925** и `n_pos=1` до **0.3883**. Формально CI пересекает 0 (`inconclusive`), но это сильнейший фиксированный бленд.
