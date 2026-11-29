---
id: E-20261130-stage2-decoupled-lambda
hypothesis: H-076
status: done
owner: k0luchiy
created: 2026-11-30
baseline: E-20261130-blend-decoupled-lambda
decision: accepted
public_ndcg: null
val_ndcg: 0.38869
delta: 0.00031
delta_ci95: [-0.00028, 0.00087]
---

# E-20261130-stage2-decoupled-lambda

## Гипотеза

H-076 — 5-fold OOF Stage2 поверх нового бленда с `decoupled-lambda` (0.38765 solo).

## Что меняется

Тот же протокол, что у `stage2-h074-fastple`: 5 фолдов, seed 0, 400 раундов с ранним
остановом, `init_score` из `E-20261130-blend-decoupled-lambda`.

## Критерий успеха (до запуска)

- Δ ≥ +0.001 к `E-20261130-blend-decoupled-lambda` с нижней границей 95% CI > 0;
- val NDCG ≥ 0.38626 (текущий лучший point estimate).

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T03:47:05, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261130-stage2-decoupled-lambda`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38869** |
| val NDCG@10 | 0.26806 |
| val NDCG@30 | 0.33501 |
| лучший шаг | 20 |
| train: лент / строк | 14,423 / 1,389,971 |
| признаков | 127 |
| время обучения, с | 287 |
| Δ к `E-20261130-blend-decoupled-lambda` (95% CI) | +0.00031 [-0.00028, +0.00087] |

Срезы val NDCG:

- feed_size: 5-20: 0.5876 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4302 (3286), recall@30 0.970, miss@30 136, 51-100: 0.3508 (3138), recall@30 0.735, miss@30 1300, 101-300: 0.2845 (5306), recall@30 0.415, miss@30 6064
- history: 0: 0.3730 (194), recall@30 0.715, miss@30 72, 1-63: 0.4019 (1760), recall@30 0.751, miss@30 655, 64-255: 0.3911 (8293), recall@30 0.719, miss@30 4460, 256: 0.3790 (4176), recall@30 0.711, miss@30 2313
- n_pos_bin: 1: 0.3846 (10742), recall@30 0.760, miss@30 2573, 2: 0.3824 (2217), recall@30 0.650, miss@30 1550, 3: 0.3992 (726), recall@30 0.565, miss@30 947, 4+: 0.4561 (738), recall@30 0.497, miss@30 2430
<!-- results:end -->

## Выводы и решение

Завершено: **0.38869** @20, Δ к новому бленду **+0.00031** с CI, пересекающим 0.
Point estimate — лучший результат системы (выше бленда 0.38838), но прирост статистически
не доказан; `accepted` как дополнительный кандидат, не как замена бленда.
