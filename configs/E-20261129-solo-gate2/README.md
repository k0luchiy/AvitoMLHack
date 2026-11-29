---
id: E-20261129-solo-gate2
hypothesis: H-078
status: done
owner: k0luchiy
created: 2026-11-29
baseline: E-20261129-solo-gate1
decision: inconclusive
public_ndcg: null
val_ndcg: 0.38418
delta: null
delta_ci95: null
---

# E-20261129-solo-gate2

## Гипотеза

H-078 (Gate 2): добавление `listwise_lambda_ndcg` (`HybridListwiseLambdaNDCG`) и гибридных голов
`hybrid_hstu=True` поверх `E-20261129-solo-gate1` улучшает ранжирование на срезах `101-300`,
`n_pos=1` и внутри `top-30`.

## Что меняется

- Наследует `E-20261129-solo-gate1`;
- `nn`: `loss="listwise_lambda_ndcg"`, `hybrid_hstu=True`.

## Критерий успеха

- Δ полного val NDCG ≥ **+0.001** к `E-20261129-solo-gate1` с нижней границей 95% CI > 0;
- рост на срезах `101-300` и `n_pos=1`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-29T12:10:19, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261129-solo-gate2`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38418** |
| val NDCG@10 | 0.26080 |
| val NDCG@30 | 0.32882 |
| лучший шаг | 50000 |
| train: лент / строк | 6,267,837 / 488,481,802 |
| признаков | 26 |
| время обучения, с | 51058 |

Срезы val NDCG:

- feed_size: 5-20: 0.5897 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4250 (3286), recall@30 0.965, miss@30 159, 51-100: 0.3429 (3138), recall@30 0.716, miss@30 1378, 101-300: 0.2790 (5306), recall@30 0.405, miss@30 6202
- history: 0: 0.3488 (194), recall@30 0.702, miss@30 77, 1-63: 0.3966 (1760), recall@30 0.747, miss@30 672, 64-255: 0.3866 (8293), recall@30 0.707, miss@30 4637, 256: 0.3758 (4176), recall@30 0.707, miss@30 2353
- n_pos_bin: 1: 0.3794 (10742), recall@30 0.753, miss@30 2651, 2: 0.3833 (2217), recall@30 0.641, miss@30 1594, 3: 0.3925 (726), recall@30 0.551, miss@30 977, 4+: 0.4489 (738), recall@30 0.478, miss@30 2517
<!-- results:end -->

## Выводы и решение

Итог: **0.38418** @50k, лучше gate1 (0.38384), но ниже цели H-078 ≥ 0.385.
Принят как база для `solo-finetune`; финальное решение по H-078 ждёт фазы 2.
