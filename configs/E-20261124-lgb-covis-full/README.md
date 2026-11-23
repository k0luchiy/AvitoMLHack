---
id: E-20261124-lgb-covis-full
hypothesis: H-023
status: draft
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-item-stats-full
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261124-lgb-covis-full

## Гипотеза

H-023 — co-visitation признаки по train. На 170 шардах `lgb-covis` дал 0.3771 против 0.3712 у item-stats. Проверяем, сохранится ли выигрыш на всех 512 шардах.

## Что меняется

Конфиг `E-20261114-lgb-covis` с `data.train_files=0`. Требуется кэш `cf1`, собранный с `--train-files 512`; `load_threads=3` во избежание перерасхода RAM. Seed 42, полный val.

## Критерий успеха (до запуска)

- val NDCG > 0.37361 у полного item-stats baseline;
- 95% CI paired bootstrap не включает 0;
- `n_pos=1` и `feed_size=101-300` не проседают.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
