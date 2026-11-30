---
id: E-20261130-lgb-covis-sid2
hypothesis: H-079
status: draft
owner: k0luchiy
created: 2026-11-30
baseline: E-20261124-lgb-covis-full
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261130-lgb-covis-sid2

## Гипотеза

H-079 — та же семантика `sid1`, но с исправленным масштабом `train until → full`:
`p1_std`/`p2_std`/`p2_logn` нормированы на миллион лент окна, а `sid_cf_sum`/`sid_cf_rec`
дополнены средними на событие истории (`sid_cf_mean`/`sid_cf_rec_mean`).

## Что меняется

От `E-20261130-lgb-covis-sid1`: `extra_feature_versions=["cf1", "sid2"]`; те же
512 шардов, seed, параметры LightGBM и временной holdout. Артефакты RQ-KMeans
переиспользуются из `rq_kmeans_sid1.npz`.

## Критерий успеха (до запуска)

- Δ полного val NDCG ≥ **+0.001** к `E-20261124-lgb-covis-full` (0.37939) с нижней
  границей 95% CI > 0;
- положительный холодный срез (`cold_frac ≥ 0.5`) без просадки `n_pos=1`;
- `sid2` должен быть не хуже `sid1` (0.37854).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
