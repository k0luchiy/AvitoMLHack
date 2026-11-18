# Feature importance — `E-20261116-cv-stage2-blend40`

> **Отчёт привязан к конкретному запуску и конфигу.** Feature importance меняется при
> изменении конфига, версии признаков, сэмплинга или модели. Не переносить выводы на
> другой `E-*` без перегенерации отчёта.

## Идентификация запуска

| Поле | Значение |
|---|---|
| experiment | `E-20261116-cv-stage2-blend40` |
| hypothesis | `H-027` |
| owner | `k0luchiy` |
| config | `configs/E-20261116-cv-stage2-blend40/config.py` |
| config.py sha256 | `c551c7ce8d88517f…` |
| run config.json sha256 | `b5a63cac334916d5…` |
| feature version | `v1` |
| extra feature versions | `[]` |
| train files | `40` |
| train from | `2026-09-17` |
| item stats | `True` |
| count ratios | `None` |
| feed weight | `None` |
| neg per feed | `40` |
| cv | `True` |
| model | `lgbm_ranker` |
| num boost round | `100` |
| best step | `50` |
| n features | `127` |
| val NDCG | `0.3717173849938971` |
| train rows | `1389971` |
| train feeds | `14423` |
| git commit | `c67fb046820b4a50aabaae08a1d4ee97485b14e9` |
| git branch | `exp/E-20261116-cv-stage2-blend40` |
| git dirty | `True` |

## Топ-20 признаков по gain

| # | feature | family | gain | share | cumulative |
|---:|---|---|---:|---:|---:|
| 1 | `f1_dm` | in_feed_context | 4657.9 | 21.17% | 21.17% |
| 2 | `category_id` | category | 2466.2 | 11.21% | 32.38% |
| 3 | `cat_first` | category | 2067.1 | 9.39% | 41.77% |
| 4 | `f3_dm` | in_feed_context | 1722.6 | 7.83% | 49.60% |
| 5 | `it_n_dm` | in_feed_context | 1379.3 | 6.27% | 55.87% |
| 6 | `it_n_rk` | in_feed_context | 1373.5 | 6.24% | 62.11% |
| 7 | `cat_wcnt_rk` | in_feed_context | 788.2 | 3.58% | 65.69% |
| 8 | `f3_rk` | in_feed_context | 738.6 | 3.36% | 69.05% |
| 9 | `cat_wcnt` | category | 485.2 | 2.21% | 71.26% |
| 10 | `f5_rk` | in_feed_context | 469.8 | 2.14% | 73.39% |
| 11 | `f1_rk` | in_feed_context | 468.6 | 2.13% | 75.52% |
| 12 | `f5_dm` | in_feed_context | 457.8 | 2.08% | 77.60% |
| 13 | `f3` | base_f | 408.7 | 1.86% | 79.46% |
| 14 | `h_max_t1_rk` | in_feed_context | 406.6 | 1.85% | 81.31% |
| 15 | `f4_dm` | in_feed_context | 335.7 | 1.53% | 82.83% |
| 16 | `h_max8_dm` | in_feed_context | 331.7 | 1.51% | 84.34% |
| 17 | `f4_rk` | in_feed_context | 331.3 | 1.51% | 85.84% |
| 18 | `h_max_t1_dm` | in_feed_context | 284.9 | 1.30% | 87.14% |
| 19 | `f4` | base_f | 262.4 | 1.19% | 88.33% |
| 20 | `it_n` | item_stats | 245.2 | 1.11% | 89.45% |

## Группы признаков

| family | features | gain share | top feature | top share |
|---|---:|---:|---|---:|
| in_feed_context | 49 | 67.29% | `f1_dm` | 21.17% |
| category | 17 | 24.06% | `category_id` | 11.21% |
| base_f | 5 | 3.78% | `f3` | 1.86% |
| history | 42 | 2.47% | `h_max8` | 0.91% |
| item_stats | 6 | 2.23% | `it_n` | 1.11% |
| candidate_set | 3 | 0.08% | `cc_max` | 0.06% |
| user_item | 5 | 0.08% | `item_norm` | 0.05% |

## Концентрация важности

- top-1: **21.17%**
- top-5: **55.87%**
- top-10: **73.39%**
- top-20: **89.45%**
- top-50: **98.25%**

- 50% gain: **5** features
- 80% gain: **14** features
- 90% gain: **21** features

- Признаков с нулевым gain: **41** из 127.

Нулевые: `cat_cnt_t1`, `cat_cnt_t10`, `cat_cnt_t2`, `cat_cnt_t3`, `cat_cnt_t5`, `cat_cnt_t6`, `cat_cnt_t7`, `cat_cnt_t8`, `cat_cnt_t9`, `cat_frac_dm`, `cc_mean`, `cc_mean_dm`, `cc_mean_rk`, `cos`, `emb_missing`, `f2_rk`, `feed_size`, `h_centroid`, `h_centroid16`, `h_cnt_t1`, `h_cnt_t10`, `h_cnt_t2`, `h_cnt_t3`, `h_cnt_t4`, `h_cnt_t5`, `h_cnt_t6`, `h_cnt_t7`, `h_cnt_t8`, `h_cnt_t9`, `h_max_s0`, `h_max_s3`, `h_max_s4`, `h_max_t10`, `h_max_t3_rk`, `h_max_t4`, `h_max_t6`, `h_max_t9`, `h_mean`, `h_n08`, `h_n09` … ещё 1
