# Feature importance — `E-20261116-lgb-item-stats-40`

> **Отчёт привязан к конкретному запуску и конфигу.** Feature importance меняется при
> изменении конфига, версии признаков, сэмплинга или модели. Не переносить выводы на
> другой `E-*` без перегенерации отчёта.

## Идентификация запуска

| Поле | Значение |
|---|---|
| experiment | `E-20261116-lgb-item-stats-40` |
| hypothesis | `H-003` |
| owner | `k0luchiy` |
| config | `configs/E-20261116-lgb-item-stats-40/config.py` |
| config.py sha256 | `31112e7f339d1d84…` |
| run config.json sha256 | `6c82bb154dc9f79b…` |
| feature version | `v1` |
| extra feature versions | `[]` |
| train files | `40` |
| train from | `2026-09-17` |
| item stats | `True` |
| count ratios | `None` |
| feed weight | `None` |
| neg per feed | `40` |
| cv | `False` |
| model | `lgbm_ranker` |
| num boost round | `3000` |
| best step | `100` |
| n features | `127` |
| val NDCG | `0.36703217135775507` |
| train rows | `1871677` |
| train feeds | `59379` |
| git commit | `a41f20dd404a29b230687f2aea3e19e3bb5e6646` |
| git branch | `exp/20261116-feature-pruning-40` |
| git dirty | `True` |

## Топ-20 признаков по gain

| # | feature | family | gain | share | cumulative |
|---:|---|---|---:|---:|---:|
| 1 | `category_id` | category | 41598.1 | 15.44% | 15.44% |
| 2 | `f1_dm` | in_feed_context | 12343.5 | 4.58% | 20.02% |
| 3 | `f5` | base_f | 10619.8 | 3.94% | 23.96% |
| 4 | `h_max_s1` | history | 8969.2 | 3.33% | 27.29% |
| 5 | `h_max8_dm` | in_feed_context | 5775.1 | 2.14% | 29.43% |
| 6 | `f4` | base_f | 5205.0 | 1.93% | 31.36% |
| 7 | `cat_first` | category | 5130.6 | 1.90% | 33.27% |
| 8 | `f4_rk` | in_feed_context | 4782.5 | 1.77% | 35.04% |
| 9 | `cc_max` | candidate_set | 4649.8 | 1.73% | 36.77% |
| 10 | `f3` | base_f | 4573.2 | 1.70% | 38.46% |
| 11 | `feed_size` | in_feed_context | 3830.0 | 1.42% | 39.89% |
| 12 | `h_max_dm` | in_feed_context | 3726.8 | 1.38% | 41.27% |
| 13 | `dot_dm` | in_feed_context | 3723.4 | 1.38% | 42.65% |
| 14 | `f5_rk` | in_feed_context | 3678.3 | 1.37% | 44.02% |
| 15 | `h_max` | history | 3638.9 | 1.35% | 45.37% |
| 16 | `f3_dm` | in_feed_context | 3616.0 | 1.34% | 46.71% |
| 17 | `h_max_rk` | in_feed_context | 3572.9 | 1.33% | 48.03% |
| 18 | `f5_dm` | in_feed_context | 3327.7 | 1.23% | 49.27% |
| 19 | `h_max8` | history | 3157.9 | 1.17% | 50.44% |
| 20 | `h_max_samecat` | history | 3077.6 | 1.14% | 51.58% |

## Группы признаков

| family | features | gain share | top feature | top share |
|---|---:|---:|---|---:|
| in_feed_context | 49 | 40.83% | `f1_dm` | 4.58% |
| history | 42 | 21.04% | `h_max_s1` | 3.33% |
| category | 17 | 20.87% | `category_id` | 15.44% |
| base_f | 5 | 9.32% | `f5` | 3.94% |
| item_stats | 6 | 2.90% | `it_n` | 0.58% |
| candidate_set | 3 | 2.58% | `cc_max` | 1.73% |
| user_item | 5 | 2.46% | `cos` | 0.80% |

## Концентрация важности

- top-1: **15.44%**
- top-5: **29.43%**
- top-10: **38.46%**
- top-20: **51.58%**
- top-50: **75.16%**

- 50% gain: **19** features
- 80% gain: **60** features
- 90% gain: **81** features

- Признаков с нулевым gain: **2** из 127.

Нулевые: `cat_cnt_t10`, `emb_missing`
