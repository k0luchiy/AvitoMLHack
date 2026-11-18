# Feature importance — `E-20261116-lgb-count-ratios`

> **Отчёт привязан к конкретному запуску и конфигу.** Feature importance меняется при
> изменении конфига, версии признаков, сэмплинга или модели. Не переносить выводы на
> другой `E-*` без перегенерации отчёта.

## Идентификация запуска

| Поле | Значение |
|---|---|
| experiment | `E-20261116-lgb-count-ratios` |
| hypothesis | `H-035` |
| owner | `k0luchiy` |
| config | `configs/E-20261116-lgb-count-ratios/config.py` |
| config.py sha256 | `00da96f5d6d49fa9…` |
| run config.json sha256 | `0d039b6994cbf316…` |
| feature version | `v1` |
| extra feature versions | `[]` |
| train files | `40` |
| train from | `2026-09-17` |
| item stats | `True` |
| count ratios | `True` |
| feed weight | `None` |
| neg per feed | `40` |
| cv | `False` |
| model | `lgbm_ranker` |
| num boost round | `3000` |
| best step | `200` |
| n features | `141` |
| val NDCG | `0.3642187510629038` |
| train rows | `1871677` |
| train feeds | `59379` |
| git commit | `ab714d05448c108f0609d588b9ff831f97383b2c` |
| git branch | `exp/E-20261116-lgb-count-ratios` |
| git dirty | `True` |

## Топ-20 признаков по gain

| # | feature | family | gain | share | cumulative |
|---:|---|---|---:|---:|---:|
| 1 | `category_id` | category | 62092.6 | 14.60% | 14.60% |
| 2 | `h_max8_dm` | in_feed_context | 11791.5 | 2.77% | 17.38% |
| 3 | `f5` | base_f | 11364.1 | 2.67% | 20.05% |
| 4 | `h_max_s1` | history | 10745.1 | 2.53% | 22.58% |
| 5 | `f1_dm` | in_feed_context | 9978.8 | 2.35% | 24.93% |
| 6 | `cc_max` | candidate_set | 7060.7 | 1.66% | 26.59% |
| 7 | `f3` | base_f | 6993.2 | 1.64% | 28.23% |
| 8 | `f4` | base_f | 6683.4 | 1.57% | 29.80% |
| 9 | `f4_rk` | in_feed_context | 6413.7 | 1.51% | 31.31% |
| 10 | `f5_dm` | in_feed_context | 5981.2 | 1.41% | 32.72% |
| 11 | `h_max` | history | 5762.3 | 1.36% | 34.07% |
| 12 | `cat_first` | category | 5572.3 | 1.31% | 35.38% |
| 13 | `dot_dm` | in_feed_context | 5203.6 | 1.22% | 36.61% |
| 14 | `feed_size` | in_feed_context | 5000.5 | 1.18% | 37.78% |
| 15 | `cos_dm` | in_feed_context | 4846.2 | 1.14% | 38.92% |
| 16 | `h_max_samecat` | history | 4560.7 | 1.07% | 40.00% |
| 17 | `f5_rk` | in_feed_context | 4498.0 | 1.06% | 41.06% |
| 18 | `dot` | user_item | 4298.7 | 1.01% | 42.07% |
| 19 | `f1_rk` | in_feed_context | 4254.7 | 1.00% | 43.07% |
| 20 | `f1` | base_f | 4180.8 | 0.98% | 44.05% |

## Группы признаков

| family | features | gain share | top feature | top share |
|---|---:|---:|---|---:|
| in_feed_context | 49 | 38.60% | `h_max8_dm` | 2.77% |
| history | 42 | 22.37% | `h_max_s1` | 2.53% |
| category | 17 | 19.25% | `category_id` | 14.60% |
| base_f | 5 | 7.68% | `f5` | 2.67% |
| count_ratio | 14 | 4.03% | `h_cnt_t1_frac` | 0.45% |
| user_item | 5 | 2.88% | `dot` | 1.01% |
| item_stats | 6 | 2.61% | `it_ctr_debiased` | 0.54% |
| candidate_set | 3 | 2.58% | `cc_max` | 1.66% |

## Концентрация важности

- top-1: **14.60%**
- top-5: **24.93%**
- top-10: **32.72%**
- top-20: **44.05%**
- top-50: **68.19%**

- 50% gain: **27** features
- 80% gain: **71** features
- 90% gain: **93** features

- Признаков с нулевым gain: **1** из 141.

Нулевые: `emb_missing`
