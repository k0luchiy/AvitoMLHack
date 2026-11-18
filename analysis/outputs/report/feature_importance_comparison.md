# Feature importance: сравнение конфигов

> Каждый столбец — отдельный зафиксированный запуск. Сравнивать доли можно только
> с оговоркой: конфиги/наборы признаков различаются. Для выводов по одному запуску
> используйте `feature_importance_<experiment>.md`.

## Идентификация

| experiment | hypothesis | config | feature version | n features | val NDCG | best step |
|---|---|---|---|---:|---:|---:|
| `E-20261116-lgb-item-stats-40` | H-003 | `configs/E-20261116-lgb-item-stats-40/config.py` | `v1` | 127 | 0.36703 | 100 |
| `E-20261116-cv-stage2-blend40` | H-027 | `configs/E-20261116-cv-stage2-blend40/config.py` | `v1` | 127 | 0.37172 | 50 |
| `E-20261116-lgb-count-ratios` | H-035 | `configs/E-20261116-lgb-count-ratios/config.py` | `v1` | 141 | 0.36422 | 200 |

## Топ-15 по каждому запуску

### `E-20261116-lgb-item-stats-40` — H-003

Конфиг: `configs/E-20261116-lgb-item-stats-40/config.py`; sha256 `31112e7f339d1d84`; features `v1`; val NDCG `0.36703`.

| # | feature | family | share |
|---:|---|---|---:|
| 1 | `category_id` | category | 15.44% |
| 2 | `f1_dm` | in_feed_context | 4.58% |
| 3 | `f5` | base_f | 3.94% |
| 4 | `h_max_s1` | history | 3.33% |
| 5 | `h_max8_dm` | in_feed_context | 2.14% |
| 6 | `f4` | base_f | 1.93% |
| 7 | `cat_first` | category | 1.90% |
| 8 | `f4_rk` | in_feed_context | 1.77% |
| 9 | `cc_max` | candidate_set | 1.73% |
| 10 | `f3` | base_f | 1.70% |
| 11 | `feed_size` | in_feed_context | 1.42% |
| 12 | `h_max_dm` | in_feed_context | 1.38% |
| 13 | `dot_dm` | in_feed_context | 1.38% |
| 14 | `f5_rk` | in_feed_context | 1.37% |
| 15 | `h_max` | history | 1.35% |
### `E-20261116-cv-stage2-blend40` — H-027

Конфиг: `configs/E-20261116-cv-stage2-blend40/config.py`; sha256 `c551c7ce8d88517f`; features `v1`; val NDCG `0.37172`.

| # | feature | family | share |
|---:|---|---|---:|
| 1 | `f1_dm` | in_feed_context | 21.17% |
| 2 | `category_id` | category | 11.21% |
| 3 | `cat_first` | category | 9.39% |
| 4 | `f3_dm` | in_feed_context | 7.83% |
| 5 | `it_n_dm` | in_feed_context | 6.27% |
| 6 | `it_n_rk` | in_feed_context | 6.24% |
| 7 | `cat_wcnt_rk` | in_feed_context | 3.58% |
| 8 | `f3_rk` | in_feed_context | 3.36% |
| 9 | `cat_wcnt` | category | 2.21% |
| 10 | `f5_rk` | in_feed_context | 2.14% |
| 11 | `f1_rk` | in_feed_context | 2.13% |
| 12 | `f5_dm` | in_feed_context | 2.08% |
| 13 | `f3` | base_f | 1.86% |
| 14 | `h_max_t1_rk` | in_feed_context | 1.85% |
| 15 | `f4_dm` | in_feed_context | 1.53% |
### `E-20261116-lgb-count-ratios` — H-035

Конфиг: `configs/E-20261116-lgb-count-ratios/config.py`; sha256 `00da96f5d6d49fa9`; features `v1`; val NDCG `0.36422`.

| # | feature | family | share |
|---:|---|---|---:|
| 1 | `category_id` | category | 14.60% |
| 2 | `h_max8_dm` | in_feed_context | 2.77% |
| 3 | `f5` | base_f | 2.67% |
| 4 | `h_max_s1` | history | 2.53% |
| 5 | `f1_dm` | in_feed_context | 2.35% |
| 6 | `cc_max` | candidate_set | 1.66% |
| 7 | `f3` | base_f | 1.64% |
| 8 | `f4` | base_f | 1.57% |
| 9 | `f4_rk` | in_feed_context | 1.51% |
| 10 | `f5_dm` | in_feed_context | 1.41% |
| 11 | `h_max` | history | 1.36% |
| 12 | `cat_first` | category | 1.31% |
| 13 | `dot_dm` | in_feed_context | 1.22% |
| 14 | `feed_size` | in_feed_context | 1.18% |
| 15 | `cos_dm` | in_feed_context | 1.14% |

## Доли gain по группам

| family | `E-20261116-lgb-item-stats-40` | `E-20261116-cv-stage2-blend40` | `E-20261116-lgb-count-ratios` |
|---|---:|---:|---:|
| in_feed_context | 40.83% | 67.29% | 38.60% |
| category | 20.87% | 24.06% | 19.25% |
| history | 21.04% | 2.47% | 22.37% |
| base_f | 9.32% | 3.78% | 7.68% |
| item_stats | 2.90% | 2.23% | 2.61% |
| user_item | 2.46% | 0.08% | 2.88% |
| candidate_set | 2.58% | 0.08% | 2.58% |
| count_ratio | 0.00% | 0.00% | 4.03% |
