---
id: E-20261130-lgb-covis-sid1
hypothesis: H-079
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-30
baseline: E-20261124-lgb-covis-full
decision: null           # accepted | rejected | inconclusive
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Ожидает полного запуска на кластере (без `--set`)._
