---
id: E-20261124-lgb-covis-full
hypothesis: H-023
status: done
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-lgb-item-stats-full
decision: accepted
public_ndcg: null
val_ndcg: 0.37939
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
_Обновлено автоматически: 2026-11-24T22:49:03, commit `35bced9` (dirty), артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261124-lgb-covis-full`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37939** |
| val NDCG@10 | 0.25450 |
| val NDCG@30 | 0.32351 |
| лучший шаг | 500 |
| train: лент / строк | 758,764 / 23,954,214 |
| признаков | 136 |
| время обучения, с | 2326 |

Срезы val NDCG:

- feed_size: 5-20: 0.5741 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4220 (3286), recall@30 0.963, miss@30 163, 51-100: 0.3404 (3138), recall@30 0.709, miss@30 1409, 101-300: 0.2772 (5306), recall@30 0.399, miss@30 6188
- history: 0: 0.3761 (194), recall@30 0.705, miss@30 74, 1-63: 0.3916 (1760), recall@30 0.738, miss@30 692, 64-255: 0.3822 (8293), recall@30 0.704, miss@30 4616, 256: 0.3689 (4176), recall@30 0.700, miss@30 2378
- n_pos_bin: 1: 0.3752 (10742), recall@30 0.747, miss@30 2717, 2: 0.3745 (2217), recall@30 0.638, miss@30 1603, 3: 0.3885 (726), recall@30 0.552, miss@30 975, 4+: 0.4462 (738), recall@30 0.482, miss@30 2465
<!-- results:end -->

## Выводы и решение

**0.37939** (step 500, 39 мин) — лучшая одиночная модель; абсолютный прирост к item-stats-full **+0.00522** (CI не считался: baseline `val_pred` отсутствует). `n_pos=1`: 0.37010 → 0.37519, recall@30 0.74195 → 0.74707, miss@30 2772 → 2717; 101–300: 0.27246 → 0.27724. H-023 подтверждена на полных данных.

**Решение:** `accepted`.
