---
id: E-20261114-cb-covis
hypothesis: H-008     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261114-lgb-covis
decision: inconclusive   # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37787        # written by tools/train.py
delta: 0.00077           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00132, 0.00281] # written by tools/train.py
---

# E-20261114-cb-covis

## Гипотеза

H-008 — Смешивание бустингов разных семейств (CatBoost YetiRank на тех же признаках) (общее описание — в `HYPOTHESES.md`).
CatBoost YetiRank (H-008) на тех же признаках с `cf1`: другое семейство бустинга для смеси.

## Что меняется

Модель — `configs/_base_/catboost.py` (YetiRank, 1500 деревьев, depth 8), как `E-20261114-cb-yetirank`; признаки и строки — как у `E-20261114-lgb-covis`.

## Критерий успеха

Это участник смеси `E-20261114-blend-covis`. Отдельно: Δ к `E-20261114-lgb-covis` с CI > 0 — accepted; CI включает 0 — inconclusive (решение по нему принимается в смеси); CI < 0 — rejected, в смесь не идёт.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-14T21:30:44, commit `8f695c3`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261114-cb-covis`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37787** |
| val NDCG@10 | 0.25271 |
| val NDCG@30 | 0.32132 |
| лучший шаг | 1400 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 136 |
| время обучения, с | 2901 |
| Δ к `E-20261114-lgb-covis` (95% CI) | +0.00077 [-0.00132, +0.00281] |

Срезы val NDCG:

- feed_size: 5-20: 0.5775 (2693), 21-50: 0.4183 (3286), 51-100: 0.3364 (3138), 101-300: 0.2761 (5306)
- history: 0: 0.3747 (194), 1-63: 0.3927 (1760), 64-255: 0.3801 (8293), 256: 0.3673 (4176)
<!-- results:end -->

## Выводы и решение

**Inconclusive** (по критерию: CI включает 0). val 0.3779, Δ к `E-20261114-lgb-covis` +0.0008 [−0.0013, +0.0028] —
лучшая одиночная модель, но отличие от LightGBM на тех же признаках не значимо. Как и `E-20261114-cb-yetirank`
на item-stats, YetiRank выходит на плато поздно (лучший шаг 1400 из 1500): можно попробовать 2000+ деревьев.
Обучение ~49 мин, RSS ~9.3 ГБ (с `load_threads=3`).

Главная польза — в смеси: `E-20261114-blend-covis` (четыре модели с `cf1`) — 0.3794, +0.0023 [+0.0006, +0.0039]
к `lgb-covis`, accepted. Тестовые предсказания сохранены (`test_pred.parquet`).
