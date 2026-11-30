---
id: E-20261130-lgb-covis-sid1
hypothesis: H-079
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-30
baseline: E-20261124-lgb-covis-full
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null
val_ndcg: 0.37854
delta: -0.00085
delta_ci95: [-0.0025, 0.00082]
---

# E-20261130-lgb-covis-sid1

## Гипотеза

H-079 — Индуктивные Semantic IDs (`RQ-KMeans`), кластерные статистики (`sid_stats`), кластерный co-visitation (`sid_cf`) и `IQP`-переходы (`sid1`). На `test` 46.5% кандидатов холодные (`item_stats = NaN`), а `cf1` покрывает только 18.1%; `sid1` переносит статистический и коллаборативный сигнал на уровень семантических кластеров `p1`/`p2` и переходов категорий.

## Что меняется

Наследует `configs/E-20261124-lgb-covis-full/config.py` (все 512 шардов train, окно `17–19.09`, 40 негативов). Единственное отличие в конфиге: `data.extra_feature_versions = ["cf1", "sid1"]` (+22 признака `SID1_COLUMNS`: 7 кластерных статистик с иерархическим Empirical Bayes сглаживанием, 7 признаков `IQP`/`sid_cf` и 8 внутриленточных `_dm`/`_rk` по полной ленте в FP32). Строгий holdout: train видит таблицы `sid1_until_2026-09-15.parquet`, `val`/`test` — `sid1_full.parquet`. Запуск строго без `--set`.

## Критерий успеха

- Δ полного `val NDCG` > 0 к `E-20261124-lgb-covis-full` (`0.37939`) с нижней границей 95% CI парного бутстрепа > 0;
- положительный прирост на холодном срезе (`missing` / `item_stats = NaN`) при покрытии `sid1` ≥ 95%;
- отсутствие просадки на ключевых сегментах `feed_size=101-300` и `n_pos=1`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T05:35:50, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261130-lgb-covis-sid1`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37854** |
| val NDCG@10 | 0.25371 |
| val NDCG@30 | 0.32264 |
| лучший шаг | 800 |
| train: лент / строк | 758,764 / 23,954,214 |
| признаков | 158 |
| время обучения, с | 4037 |
| Δ к `E-20261124-lgb-covis-full` (95% CI) | -0.00085 [-0.00250, +0.00082] |

Срезы val NDCG:

- feed_size: 5-20: 0.5758 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4201 (3286), recall@30 0.962, miss@30 168, 51-100: 0.3387 (3138), recall@30 0.706, miss@30 1411, 101-300: 0.2762 (5306), recall@30 0.403, miss@30 6199
- history: 0: 0.3613 (194), recall@30 0.710, miss@30 72, 1-63: 0.3921 (1760), recall@30 0.740, miss@30 691, 64-255: 0.3814 (8293), recall@30 0.705, miss@30 4629, 256: 0.3679 (4176), recall@30 0.699, miss@30 2386
- n_pos_bin: 1: 0.3741 (10742), recall@30 0.748, miss@30 2709, 2: 0.3760 (2217), recall@30 0.639, miss@30 1599, 3: 0.3863 (726), recall@30 0.550, miss@30 981, 4+: 0.4430 (738), recall@30 0.479, miss@30 2489
<!-- results:end -->

## Выводы и решение

Гейт не пройден: **0.37854** @800, Δ к `lgb-covis-full` **−0.00085**
[−0.00250, +0.00082]. Общий NDCG не вырос, CI включает 0; `sid1` в таком виде
не идёт в GBDT/NN. H-079 закрывается как rejected.
