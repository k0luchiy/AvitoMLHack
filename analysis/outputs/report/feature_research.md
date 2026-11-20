# Feature research — все запуски с feature_importance

> Отчёт собран из `$AVITO_WORK_DIR/runs/*`. Для каждого запуска записаны config, SHA-256, feature version, objective, val NDCG. Разные группы запусков не смешиваются: feature importance зависит от конфига и лосса.

## Запуски и группы

| experiment | group | hypothesis | feature_version | n_features | objective | val_ndcg | config | config_sha |
|---|---|---|---|---|---|---|---|---|
| E-20261113-lgb-hist-v1 | hist_v1_113 | H-001 | v1 | 113 | lambdarank | 0.3683 | configs/E-20261113-lgb-hist-v1/config.py | e39b24fa57715150940742a3603d5fddd1486c8dbb0323b154846790ecd76f0d |
| E-20261115-lgb-item-stats-aged | ranking_full_127 | H-025 | v1 | 127 | lambdarank | 0.3707 | configs/E-20261115-lgb-item-stats-aged/config.py | 26b723e1d5b03c039a0ce54530dd639c98546e031f92e0139a9074a68e479785 |
| E-20261115-lgb-item-stats-repro | ranking_full_127 | H-003 | v1 | 127 | lambdarank | 0.3712 | configs/E-20261115-lgb-item-stats-repro/config.py | ec10d30af58b96815d18dd1acc5050c8a36c4e9c4b23b0980aad2dc9f5716b6e |
| E-20261115-lgb-pca-embedding | added_features | H-015 | v1 | 129 | lambdarank | 0.3685 | configs/E-20261115-lgb-pca-embedding/config.py | 7920aff94e0fdd70a234a137d373154404f1fa170373e31288b9f439aeb73c99 |
| E-20261115-lgb-pca-item-stats | added_features | H-015 | v1 | 143 | lambdarank | 0.3708 | configs/E-20261115-lgb-pca-item-stats/config.py | bc960b75061c618088e3525f7591f0ed60a1f80c6104bdb158b0a8d328c95c28 |
| E-20261116-cv-stage2-blend40 | stage2 | H-027 | v1 | 127 | lambdarank | 0.3717 | configs/E-20261116-cv-stage2-blend40/config.py | c551c7ce8d88517f40518f6a7403c2851102fe5fe224598b3094f0fdde70bda3 |
| E-20261116-lgb-clean | drop_ablations | H-030 | v1 | 105 | lambdarank | 0.3635 | configs/E-20261116-lgb-clean/config.py | b4f830e2c037bef69faa5998ee0699d587ba98302bf4065ef97feaa441eac64e |
| E-20261116-lgb-count-ratios | added_features | H-035 | v1 | 141 | lambdarank | 0.3642 | configs/E-20261116-lgb-count-ratios/config.py | 00da96f5d6d49fa957d5f65e02aa5de5f4fbcf6fa37dd8e500df5f3f4d6b5eeb |
| E-20261116-lgb-drop-category | drop_ablations | H-004 | v1 | 125 | lambdarank | 0.3639 | configs/E-20261116-lgb-drop-category/config.py | d7650add889f7e73c57f29583e04a25a0c44fc57a9a7f8be1b28e7c94666d41d |
| E-20261116-lgb-drop-hcnt1 | drop_ablations | H-028 | v1 | 126 | lambdarank | 0.3663 | configs/E-20261116-lgb-drop-hcnt1/config.py | f4f649f0ff14482b9bd4a3e669785105a28d600b7f6513999042194ad47970c3 |
| E-20261116-lgb-drop-noisy | drop_ablations | H-027 | v1 | 115 | lambdarank | 0.3641 | configs/E-20261116-lgb-drop-noisy/config.py | 79ca647fa36a3b8db969f3f7f961fea7bd059113ece5d4fb87b18346a4467249 |
| E-20261116-lgb-drop-weak | drop_ablations | H-029 | v1 | 118 | lambdarank | 0.3638 | configs/E-20261116-lgb-drop-weak/config.py | a6006b8de48d740f0a2f6495e33975e30ddf14be5c66306e641607bacabb9ae2 |
| E-20261116-lgb-feed-balanced | ranking_full_127 | H-034 | v1 | 127 | lambdarank | 0.3621 | configs/E-20261116-lgb-feed-balanced/config.py | 4d8118d961a9182205ff1829e27eb1e22500c100de8a19b58462846de9776a92 |
| E-20261116-lgb-hist-cap100 | ranking_full_127 | H-033 | v3_cap100 | 127 | lambdarank | 0.3647 | configs/E-20261116-lgb-hist-cap100/config.py | 9949c4b5faded78b0cea249c15144196b73003021da907440f38f26024cd962c |
| E-20261116-lgb-item-stats-40 | ranking_full_127 | H-003 | v1 | 127 | lambdarank | 0.3670 | configs/E-20261116-lgb-item-stats-40/config.py | 31112e7f339d1d848988016d0ebe4d1d2abe93328954e8f3c40c44714ec8396c |
| E-20261116-lgb-neg80 | ranking_full_127 | H-036 | v1 | 127 | lambdarank | 0.3641 | configs/E-20261116-lgb-neg80/config.py | ea50863aeebf8948387ec7aebdee53a50778eafc0d1f623d5b1de59cfe6cdd62 |
| E-20261119-cv-stage2-p | stage2 | H-027 | v1 | 128 | lambdarank | 0.3713 | configs/E-20261119-cv-stage2-p/config.py | 06772f2008e4f4c4cd86564e0d25f907b8c965a08627468d77232e7e161fec54 |
| E-20261119-cv-stage2-risk | stage2 | H-027 | v1 | 128 | lambdarank | 0.3710 | configs/E-20261119-cv-stage2-risk/config.py | d1431d875d5b7dd2a63209cbf2d0979f0b4c665086ea0efaa30581ed099a5a0e |
| E-20261119-lgb-relevance | binary_relevance | H-041 | v1 | 127 | binary | 0.3698 | configs/E-20261119-lgb-relevance/config.py | 4e8291baeb3bcc1e4dc75d8485aa7444c7011d1770f82f03c028d710f2c885d2 |
| E-20261120-lgb-relevance-w10 | binary_relevance | H-047 | v1 | 127 | binary | 0.3694 | configs/E-20261120-lgb-relevance-w10/config.py | b9e181b9c75cd66d4569a2da8b25fdfcb593adb92207d714236eb1bfbcf757b1 |
| E-20261120-lgb-relevance-w5 | binary_relevance | H-047 | v1 | 127 | binary | 0.3681 | configs/E-20261120-lgb-relevance-w5/config.py | 900a4dc358f38eb4cf2187545f875833d0fb2829ccb71b0be1b5abac45ec0a5a |
| E-20261120-lgb-sizeweight-a05 | ranking_full_127 | H-048 | v1 | 127 | lambdarank | 0.3660 | configs/E-20261120-lgb-sizeweight-a05/config.py | ed30934c4de039abbee1473675c2c690bb468fbfa9be9574617d02ed4a857d5e |
| E-20261120-lgb-sizeweight-a10 | ranking_full_127 | H-048 | v1 | 127 | lambdarank | 0.3660 | configs/E-20261120-lgb-sizeweight-a10/config.py | f14f8a8a5f9ae5f1e8bcc0a8a67c193d8624cf1e35f537c7d9189d368c4bbb1e |

## Стабильные важные признаки по группам

### added_features (3 runs)

| feature | family | mean_share | mean_rank_present | top20_freq | runs_present |
|---|---|---|---|---|---|
| category_id | category | 0.1496 | 1.0000 | 1.0000 | 3 |
| f1_dm | in_feed_context | 0.0452 | 3.0000 | 1.0000 | 3 |
| f5 | base_f | 0.0323 | 3.3333 | 1.0000 | 3 |
| h_max_s1 | history | 0.0315 | 3.6667 | 1.0000 | 3 |
| f4 | base_f | 0.0255 | 6.0000 | 1.0000 | 3 |
| h_max8_dm | in_feed_context | 0.0195 | 10.0000 | 1.0000 | 3 |
| f4_rk | in_feed_context | 0.0180 | 8.3333 | 1.0000 | 3 |
| cc_max | candidate_set | 0.0179 | 9.0000 | 1.0000 | 3 |
| f3 | base_f | 0.0172 | 9.3333 | 1.0000 | 3 |
| feed_size | in_feed_context | 0.0157 | 11.6667 | 1.0000 | 3 |
| f5_dm | in_feed_context | 0.0153 | 12.3333 | 1.0000 | 3 |
| f3_dm | in_feed_context | 0.0152 | 16.3333 | 0.6667 | 3 |
| h_max | history | 0.0149 | 13.0000 | 1.0000 | 3 |
| h_max_dm | in_feed_context | 0.0147 | 15.0000 | 0.6667 | 3 |
| cat_first | category | 0.0139 | 14.0000 | 1.0000 | 3 |
| f5_rk | in_feed_context | 0.0138 | 15.6667 | 0.6667 | 3 |
| h_max8_rk | in_feed_context | 0.0132 | 25.0000 | 0.3333 | 3 |
| dot_dm | in_feed_context | 0.0126 | 18.0000 | 0.6667 | 3 |
| cos_dm | in_feed_context | 0.0125 | 16.6667 | 1.0000 | 3 |
| h_max_samecat | history | 0.0116 | 18.6667 | 0.6667 | 3 |

### binary_relevance (3 runs)

| feature | family | mean_share | mean_rank_present | top20_freq | runs_present |
|---|---|---|---|---|---|
| feed_size | in_feed_context | 0.1560 | 1.0000 | 1.0000 | 3 |
| f1_dm | in_feed_context | 0.1008 | 2.0000 | 1.0000 | 3 |
| category_id | category | 0.0894 | 3.0000 | 1.0000 | 3 |
| h_max32 | history | 0.0517 | 4.3333 | 1.0000 | 3 |
| f5 | base_f | 0.0490 | 4.6667 | 1.0000 | 3 |
| f3_dm | in_feed_context | 0.0351 | 6.6667 | 1.0000 | 3 |
| h_max_t1 | history | 0.0294 | 8.3333 | 1.0000 | 3 |
| h_max_s1 | history | 0.0272 | 8.3333 | 1.0000 | 3 |
| h_max | history | 0.0252 | 9.0000 | 1.0000 | 3 |
| h_max8_dm | in_feed_context | 0.0239 | 10.3333 | 1.0000 | 3 |
| cat_first | category | 0.0233 | 11.3333 | 1.0000 | 3 |
| h_max_samecat | history | 0.0225 | 12.0000 | 1.0000 | 3 |
| f1 | base_f | 0.0184 | 14.3333 | 1.0000 | 3 |
| cat_cnt16 | category | 0.0173 | 15.6667 | 0.6667 | 3 |
| h_cnt_t1 | history | 0.0163 | 14.6667 | 1.0000 | 3 |
| dot_dm | in_feed_context | 0.0161 | 14.6667 | 1.0000 | 3 |
| h_max8 | history | 0.0129 | 18.3333 | 0.6667 | 3 |
| f5_dm | in_feed_context | 0.0109 | 18.0000 | 1.0000 | 3 |
| cos_dm | in_feed_context | 0.0106 | 18.0000 | 1.0000 | 3 |
| f4 | base_f | 0.0094 | 19.3333 | 0.6667 | 3 |

### drop_ablations (5 runs)

| feature | family | mean_share | mean_rank_present | top20_freq | runs_present |
|---|---|---|---|---|---|
| category_id | category | 0.1273 | 1.0000 | 0.8000 | 4 |
| f1_dm | in_feed_context | 0.0405 | 2.8000 | 1.0000 | 5 |
| f5 | base_f | 0.0330 | 3.2000 | 1.0000 | 5 |
| h_max_s1 | history | 0.0320 | 3.2000 | 1.0000 | 5 |
| cat_first | category | 0.0209 | 9.2000 | 1.0000 | 5 |
| cc_max | candidate_set | 0.0185 | 8.2000 | 1.0000 | 5 |
| h_max8_dm | in_feed_context | 0.0174 | 10.6000 | 1.0000 | 5 |
| f3 | base_f | 0.0171 | 10.0000 | 1.0000 | 5 |
| h_max_dm | in_feed_context | 0.0163 | 11.6000 | 1.0000 | 5 |
| dot_dm | in_feed_context | 0.0158 | 13.6000 | 0.8000 | 5 |
| h_max | history | 0.0143 | 16.2000 | 0.6000 | 5 |
| f5_dm | in_feed_context | 0.0141 | 15.0000 | 1.0000 | 5 |
| f3_dm | in_feed_context | 0.0139 | 18.6000 | 0.6000 | 5 |
| feed_size | in_feed_context | 0.0135 | 16.2000 | 0.8000 | 5 |
| f1_rk | in_feed_context | 0.0129 | 14.2000 | 1.0000 | 5 |
| f4_rk | in_feed_context | 0.0127 | 6.3333 | 0.6000 | 3 |
| f5_rk | in_feed_context | 0.0124 | 17.8000 | 0.6000 | 5 |
| f4 | base_f | 0.0123 | 6.3333 | 0.6000 | 3 |
| f1 | base_f | 0.0113 | 19.8000 | 0.4000 | 5 |
| h_max_t1 | history | 0.0112 | 21.0000 | 0.2000 | 5 |

### hist_v1_113 (1 runs)

| feature | family | mean_share | mean_rank_present | top20_freq | runs_present |
|---|---|---|---|---|---|
| category_id | category | 0.1566 | 1.0000 | 1.0000 | 1 |
| f1_dm | in_feed_context | 0.0732 | 2.0000 | 1.0000 | 1 |
| f5 | base_f | 0.0442 | 3.0000 | 1.0000 | 1 |
| h_max_s1 | history | 0.0434 | 4.0000 | 1.0000 | 1 |
| f4 | base_f | 0.0376 | 5.0000 | 1.0000 | 1 |
| h_max_dm | in_feed_context | 0.0281 | 6.0000 | 1.0000 | 1 |
| f5_dm | in_feed_context | 0.0241 | 7.0000 | 1.0000 | 1 |
| cc_max | candidate_set | 0.0227 | 8.0000 | 1.0000 | 1 |
| f3 | base_f | 0.0217 | 9.0000 | 1.0000 | 1 |
| f3_dm | in_feed_context | 0.0212 | 10.0000 | 1.0000 | 1 |
| h_max8_rk | in_feed_context | 0.0198 | 11.0000 | 1.0000 | 1 |
| f4_rk | in_feed_context | 0.0195 | 12.0000 | 1.0000 | 1 |
| feed_size | in_feed_context | 0.0182 | 13.0000 | 1.0000 | 1 |
| h_max | history | 0.0179 | 14.0000 | 1.0000 | 1 |
| h_max_samecat | history | 0.0145 | 15.0000 | 1.0000 | 1 |
| cos_dm | in_feed_context | 0.0143 | 16.0000 | 1.0000 | 1 |
| f5_rk | in_feed_context | 0.0139 | 17.0000 | 1.0000 | 1 |
| cat_first | category | 0.0139 | 18.0000 | 1.0000 | 1 |
| dot_dm | in_feed_context | 0.0132 | 19.0000 | 1.0000 | 1 |
| h_max_t1_dm | in_feed_context | 0.0128 | 20.0000 | 1.0000 | 1 |

### ranking_full_127 (8 runs)

| feature | family | mean_share | mean_rank_present | top20_freq | runs_present |
|---|---|---|---|---|---|
| category_id | category | 0.1444 | 1.0000 | 1.0000 | 8 |
| f1_dm | in_feed_context | 0.0428 | 2.5000 | 1.0000 | 8 |
| f5 | base_f | 0.0321 | 3.5000 | 1.0000 | 8 |
| h_max_s1 | history | 0.0292 | 4.2500 | 1.0000 | 8 |
| feed_size | in_feed_context | 0.0251 | 9.1250 | 0.8750 | 8 |
| f4 | base_f | 0.0208 | 7.1250 | 1.0000 | 8 |
| h_max8_dm | in_feed_context | 0.0196 | 6.6250 | 1.0000 | 8 |
| cc_max | candidate_set | 0.0182 | 8.1250 | 1.0000 | 8 |
| f4_rk | in_feed_context | 0.0172 | 8.5000 | 1.0000 | 8 |
| f3 | base_f | 0.0157 | 13.2500 | 0.8750 | 8 |
| cat_first | category | 0.0150 | 11.8750 | 1.0000 | 8 |
| h_max_dm | in_feed_context | 0.0146 | 12.3750 | 1.0000 | 8 |
| h_max_rk | in_feed_context | 0.0132 | 25.3750 | 0.6250 | 8 |
| h_max | history | 0.0129 | 16.5000 | 0.8750 | 8 |
| f5_dm | in_feed_context | 0.0128 | 15.6250 | 1.0000 | 8 |
| dot_dm | in_feed_context | 0.0128 | 17.5000 | 0.7500 | 8 |
| f5_rk | in_feed_context | 0.0126 | 16.3750 | 0.8750 | 8 |
| f3_dm | in_feed_context | 0.0126 | 19.5000 | 0.6250 | 8 |
| h_max_samecat | history | 0.0121 | 20.7500 | 0.7500 | 8 |
| cos_dm | in_feed_context | 0.0118 | 18.2500 | 0.3750 | 8 |

### stage2 (3 runs)

| feature | family | mean_share | mean_rank_present | top20_freq | runs_present |
|---|---|---|---|---|---|
| f1_dm | in_feed_context | 0.2194 | 1.0000 | 1.0000 | 3 |
| cat_first | category | 0.1063 | 3.0000 | 1.0000 | 3 |
| category_id | category | 0.1063 | 3.0000 | 1.0000 | 3 |
| it_n_rk | in_feed_context | 0.0668 | 5.3333 | 1.0000 | 3 |
| stack__E-20261119-lgb-relevance | other | 0.0513 | 2.0000 | 0.3333 | 1 |
| it_n_dm | in_feed_context | 0.0470 | 6.0000 | 1.0000 | 3 |
| f3_dm | in_feed_context | 0.0421 | 7.0000 | 1.0000 | 3 |
| f3_rk | in_feed_context | 0.0362 | 7.0000 | 1.0000 | 3 |
| stack__E-20261119-expected-loss-risk | other | 0.0354 | 3.0000 | 0.3333 | 1 |
| cat_wcnt_rk | in_feed_context | 0.0274 | 8.0000 | 1.0000 | 3 |
| cat_wcnt | category | 0.0166 | 11.6667 | 1.0000 | 3 |
| f1_rk | in_feed_context | 0.0163 | 12.3333 | 1.0000 | 3 |
| f5_rk | in_feed_context | 0.0157 | 13.0000 | 1.0000 | 3 |
| f5_dm | in_feed_context | 0.0155 | 13.3333 | 1.0000 | 3 |
| f4_dm | in_feed_context | 0.0145 | 12.6667 | 1.0000 | 3 |
| f3 | base_f | 0.0129 | 16.6667 | 1.0000 | 3 |
| h_max_t1_rk | in_feed_context | 0.0122 | 17.0000 | 0.6667 | 3 |
| it_n | item_stats | 0.0119 | 16.6667 | 1.0000 | 3 |
| f4_rk | in_feed_context | 0.0114 | 18.3333 | 0.6667 | 3 |
| f4 | base_f | 0.0104 | 19.0000 | 0.6667 | 3 |

## Группы признаков: ranking_full_127

| family | features | mean_share | top_feature | top_share |
|---|---|---|---|---|
| in_feed_context | 49 | 0.4189 | f1_dm | 0.0428 |
| history | 42 | 0.2176 | h_max_s1 | 0.0292 |
| category | 17 | 0.1928 | category_id | 0.1444 |
| base_f | 5 | 0.0878 | f5 | 0.0321 |
| item_stats | 6 | 0.0288 | it_ctr_debiased | 0.0061 |
| user_item | 5 | 0.0273 | dot | 0.0087 |
| candidate_set | 3 | 0.0269 | cc_max | 0.0182 |

## Качество признаков

Наибольшая доля NaN/240+ в train/val:

| split | feature | null_share | nan_share | mean | p50 | p99 |
|---|---|---|---|---|---|---|
| train | h_max_t10 | 0.0000 | 0.9475 | 0.7242 | 0.7593 | 0.9930 |
| val | h_max_t10 | 0.0000 | 0.9296 | 0.6701 | 0.6833 | 0.9849 |
| train | h_max_t9 | 0.0000 | 0.6263 | 0.5636 | 0.5596 | 0.9679 |
| val | h_max_t9 | 0.0000 | 0.6022 | 0.5509 | 0.5444 | 0.9486 |
| val | h_max_s5 | 0.0000 | 0.6001 | 0.5504 | 0.5426 | 0.9378 |
| train | h_max_s5 | 0.0000 | 0.5862 | 0.5717 | 0.5661 | 0.9564 |
| train | h_max_t8 | 0.0000 | 0.5030 | 0.5554 | 0.5431 | 0.9370 |
| val | h_max_t8 | 0.0000 | 0.4945 | 0.5396 | 0.5270 | 0.9194 |
| val | h_max_s4 | 0.0000 | 0.4655 | 0.5797 | 0.5760 | 0.9601 |
| train | h_max_s4 | 0.0000 | 0.4509 | 0.6085 | 0.6106 | 0.9762 |
| train | h_max_s3 | 0.0000 | 0.4402 | 0.5838 | 0.5798 | 0.9728 |
| val | h_max_s3 | 0.0000 | 0.4318 | 0.5658 | 0.5590 | 0.9566 |
| train | h_max_t6 | 0.0000 | 0.4291 | 0.5836 | 0.5775 | 0.9527 |
| val | h_max_t6 | 0.0000 | 0.4143 | 0.5647 | 0.5555 | 0.9364 |
| train | h_max_t5 | 0.0000 | 0.3810 | 0.5921 | 0.5884 | 0.9546 |
| train | h_max_t7 | 0.0000 | 0.3762 | 0.6046 | 0.6066 | 0.9803 |
| val | h_max_t5 | 0.0000 | 0.3724 | 0.5740 | 0.5668 | 0.9394 |
| val | h_max_t7 | 0.0000 | 0.3501 | 0.5892 | 0.5889 | 0.9656 |
| train | h_max_t4 | 0.0000 | 0.2490 | 0.6391 | 0.6437 | 0.9841 |
| val | h_max_t4 | 0.0000 | 0.2413 | 0.6209 | 0.6222 | 0.9736 |
| val | h_max_t2 | 0.0000 | 0.1639 | 0.6728 | 0.6831 | 0.9773 |
| train | h_max_t2 | 0.0000 | 0.1594 | 0.6962 | 0.7121 | 0.9866 |
| val | h_max_samecat | 0.0000 | 0.1584 | 0.7764 | 0.8506 | 0.9918 |
| train | h_max_samecat | 0.0000 | 0.1355 | 0.8280 | 0.8927 | 0.9952 |
| val | h_max_t3 | 0.0000 | 0.0999 | 0.6655 | 0.6734 | 0.9752 |

## Избыточность (топ корреляций)

| feature_a | feature_b | pearson | spearman | abs_pearson |
|---|---|---|---|---|
| h_centroid_rk | h_mean_rk | 1.0000 | 1.0000 | 1.0000 |
| cos_dm | dot_dm | 1.0000 | 1.0000 | 1.0000 |
| cos | dot | 1.0000 | 1.0000 | 1.0000 |
| cos_rk | dot_rk | 0.9998 | 0.9998 | 0.9998 |
| h_centroid_dm | h_mean_dm | 0.9958 | 0.9989 | 0.9958 |
| emb_missing | item_norm | -0.9944 | -0.0184 | 0.9944 |
| f4_dm | f4_rk | 0.9873 | 0.9898 | 0.9873 |
| f5_dm | f5_rk | 0.9748 | 0.9767 | 0.9748 |
| f4 | f4_dm | 0.9747 | 0.9768 | 0.9747 |
| f5 | f5_dm | 0.9654 | 0.9681 | 0.9654 |
| cat_cnt16 | cat_wcnt | 0.9649 | 0.9375 | 0.9649 |
| h_centroid16_dm | h_wmean_dm | 0.9644 | 0.9638 | 0.9644 |
| f4 | f4_rk | 0.9623 | 0.9635 | 0.9623 |
| h_max8_dm | h_max8_rk | 0.9558 | 0.9707 | 0.9558 |
| h_max_t3_dm | h_max_t3_rk | 0.9527 | 0.9726 | 0.9527 |
| cc_mean | cos_feed_centroid | 0.9515 | 0.9579 | 0.9515 |
| h_centroid16_rk | h_wmean_rk | 0.9503 | 0.9501 | 0.9503 |
| h_max_t2_dm | h_max_t2_rk | 0.9503 | 0.9683 | 0.9503 |
| h_top5_dm | h_top5_rk | 0.9489 | 0.9769 | 0.9489 |
| h_max_t1_dm | h_max_t1_rk | 0.9471 | 0.9751 | 0.9471 |

## VIF (топ)

| feature | vif | r2 |
|---|---|---|
| cat_cnt | 1000000000000.0 | 1.0000 |
| cat_cnt_t1 | 1000000000000.0 | 1.0000 |
| cat_cnt_t10 | 1000000000000.0 | 1.0000 |
| cat_cnt_t2 | 1000000000000.0 | 1.0000 |
| cat_cnt_t3 | 1000000000000.0 | 1.0000 |
| cat_cnt_t4 | 1000000000000.0 | 1.0000 |
| cat_cnt_t5 | 1000000000000.0 | 1.0000 |
| cat_cnt_t6 | 1000000000000.0 | 1.0000 |
| cat_cnt_t7 | 1000000000000.0 | 1.0000 |
| cat_cnt_t8 | 1000000000000.0 | 1.0000 |
| cat_cnt_t9 | 1000000000000.0 | 1.0000 |
| h_cnt_t1 | 1000000000000.0 | 1.0000 |
| h_cnt_t10 | 1000000000000.0 | 1.0000 |
| h_cnt_t2 | 1000000000000.0 | 1.0000 |
| h_cnt_t3 | 1000000000000.0 | 1.0000 |

## Train→val shift (топ KS)

| feature | ks_train_val | ks_val_test | psi_train_val | psi_val_test | mean_train | mean_val |
|---|---|---|---|---|---|---|
| h_cnt_t1 | 0.2768 | 0.0093 | 1.2116 | 0.0016 | 98.3378 | 77.0249 |
| cc_mean | 0.1628 | 0.0074 | 0.1973 | 0.0006 | 0.5304 | 0.4901 |
| dot | 0.1542 | 0.0124 | 0.1268 | 0.0018 | 32857.6 | 31064.9 |
| cos | 0.1542 | 0.0124 | 0.1269 | 0.0018 | 0.5013 | 0.4739 |
| h_max32 | 0.1523 | 0.0015 | 0.1373 | 0.0000 | 0.7881 | 0.7349 |
| h_max_samecat | 0.1485 | 0.0030 | 0.1388 | 0.0000 | 0.8280 | 0.7764 |
| h_max | 0.1427 | 0.0007 | 0.1215 | 0.0000 | 0.8461 | 0.8042 |
| h_top5 | 0.1418 | 0.0015 | 0.1149 | 0.0000 | 0.8028 | 0.7599 |
| h_max_t1 | 0.1404 | 0.0017 | 0.1154 | 0.0000 | 0.8278 | 0.7841 |
| h_n08 | 0.1392 | 0.0038 | 0.0951 | 0.0001 | 11.2538 | 7.6306 |
| h_max8 | 0.1385 | 0.0025 | 0.1224 | 0.0000 | 0.7082 | 0.6537 |
| hist_len | 0.1383 | 0.0166 | 0.0548 | 0.0035 | 186.9 | 173.5 |
| cc_max | 0.1352 | 0.0058 | 0.1051 | 0.0002 | 0.8913 | 0.8643 |
| h_n09 | 0.1325 | 0.0014 | 0.0842 | 0.0000 | 3.1687 | 1.8282 |
| h_max_t10 | 0.1294 | 0.0127 | 0.1115 | 0.0021 | 0.7242 | 0.6701 |

## Что делать с фичами

1. **Не выкидывать фичи по одиночной важности.** H-029…H-032 и H-004 показали, что удаление ухудшает: деревья используют слабые/скореллированные признаки через взаимодействия.
2. **Добавлять только новые версии признаков.** Новый блок/колонки меняют кэш; имя версии обязательно.
3. **Главный сигнал — контекст и группа признаков `category`/`history`.** Это видно по mean gain share; удаление `category_id` стоит −0.0031.
4. **item stats полезны, но покрытие неполное** (65% val, ~54% test). Стоит добавить индикаторы покрытия и fallback по категории/эмбеддинговым соседям; H-033/H-035 показали, что «чинить» длину истории напрямую не надо.
5. **Избыточность терпима.** `cos≈dot`, `cat_cnt*` линейно зависимы, `h_centroid_rk≈h_mean_rk`; для деревьев это не ошибка, для линейных/NN моделей — нужна обработка.
6. **Covis — самый сильный новый блок (H-023).** Следующий шаг — H-028 (нормировка на популярность) и полный 170-шардовый запуск.
7. **Сильные сдвиги train→val**: `h_cnt_t1`, `cc_mean`, `dot/cos`, `h_max32`. Это зона риска; причины — другой состав кандидатов в val/test, а не просто shuffle.
8. **Сегменты важнее глобальных весов**: крупные ленты дают 42.7% loss, история 64–255 — 57.5%; H-034/H-048/H-036 показали, что глобальные веса/negative budget не работают; нужны таргетированные признаки/модели.
9. **Смотреть importance только вместе с конфигом.** В отчёте есть SHA конфигов и валидационная метрика запуска.

## Ограничения

- Feature importance — gain в конкретной модели; это не причинный эффект и не гарантия прироста при добавлении/удалении.
- Разные objective (lambdarank, binary) и разные версии признаков разнесены по группам.
- Таблицы качества/сдвига/корреляций взяты из предыдущих analysis-скриптов; они привязаны к их конфигу (см. `analysis/config.yaml`).
