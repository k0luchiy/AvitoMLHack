# Avito ML Cup 2026 — анализ данных

_Сгенерировано из коммита `303c875`. Все таблицы — в `analysis/outputs/csv/`, графики — в `analysis/outputs/figures/`._

_Краткие выводы: [conclusions.md](conclusions.md)._

> Детальная статистика train — по 40 из 512 шардов (245 542 ленты, 19,1 млн кандидатов). Val/test — полностью. Test-метки недоступны, поэтому test анализируется только по фичам и пересечениям.

## 0. TL;DR

- Позитивов в train **2.22%** (до сэмплинга), в val — **1.58%**; медиана — **1 позитив на ленту**.
- **Размер ленты — главный конфаундер:** в лентах 5–20 кандидатов target rate ~10%, в лентах 201–300 — ~0.8–1.1%.
- **Train и val/test — разные распределения:** в train больше маленьких лент, длиннее истории, выше positive rate; val и test ближе друг к другу.
- **В train сильный position bias:** 6,1% позитивов на позициях 0–9 против ~1% на 250–259; в val/test порядок случайный.
- **История — сильный сигнал**, но 14–15% событий без эмбеддинга, 1,1–1,4% лент с пустой историей.
- **Кандидат никогда не встречается в своей истории** (0/1000 лент) — точное совпадение `item_id` бесполезно.
- **65% val-айтемов и 53,5% test-айтемов** есть в train; пользователей — только 31,8% и 30,3%.
- **`category_id` — топ по gain, но приоры сдвинуты** train→val; это риск для private.
- **f1/f3 сильно коррелируют (0,798)**, f2 почти бесполезен, f4 меняет знак корреляции train→val.
- **Модель `lgb-hist-v1`:** val NDCG **0.3683**, NDCG@30 **0.3092**; ROC AUC **0.694**; лучший подтверждённый эксперимент — **blend-covis 0.37939**.

## 1. Что лежит в датасете

| split | parquet_files | feeds | candidates | candidates_per_feed | embedding_rows | embedding_dim | embedding_dtype | memmap_bytes | memmap_gib |
|---|---|---|---|---|---|---|---|---|---|
| train | 512 | 3151208 | 246745836 | 78.3000 | 81557944 | 128 | int8 | 10439416832 | 9.7200 |
| val | 64 | 14423 | 1389971 | 96.3700 | 2516711 | 128 | int8 | 322139008 | 0.3000 |
| test | 64 | 28595 | 2904806 | 101.5800 | 4710948 | 128 | int8 | 603001344 | 0.5600 |

![Размеры сплитов](../figures/01_split_sizes.png)

![Размер memmap эмбеддингов](../figures/02_memmap_size.png)


### Схема

| column | dtype | role |
|---|---|---|
| feed_id | Int32 | key |
| timestamp | Int32 | key/time |
| user_id | Int32 | key (not a feature) |
| category_id | List(Int8) | feature/categorical |
| f1 | List(Float32) | feature/numeric |
| f2 | List(Float32) | feature/numeric |
| f3 | List(Float32) | feature/numeric |
| f4 | List(Float32) | feature/numeric |
| f5 | List(Float32) | feature/numeric |
| pos | List(Int16) | train-only exposure artifact (not a feature) |
| target | List(Int8) | label |
| item_id__embedding_idx | List(Int32) | index (not a feature) |
| item_id | List(Int32) | key (not a feature) |
| user_embedding | List(Int8) | feature source |
| history__item_id | List(Int32) | history key (not a feature) |
| history__category_id | List(Int8) | history feature source |
| history__event_type | List(Int8) | history feature source |
| history__event_source | List(Int8) | history feature source |
| history__item_id__embedding_idx | List(Int32) | history index (not a feature) |


### Качество и пропуски

| split | issue | value |
|---|---|---|
| train | feeds | 245542 |
| train | candidates_in_sample | 19112365 |
| train | history_events_in_sample | 45525487 |
| train | empty_history_share | 0.0110 |
| train | missing_item_embedding_share | 3.08e-05 |
| train | missing_history_embedding_share | 0.1550 |
| train | target_rate | 0.0222 |
| train | feeds_without_positives | 0 |
| train | positives_per_feed_mean | 1.7292 |
| train | positives_per_feed_max | 151 |
| train | zero_user_embedding_share | 0.0267 |
| train | pos_null_share_in_sample | 0 |
| train | duplicate_pairs_in_sample | 0 |
| val | feeds | 14423 |
| val | candidates_in_sample | 1389971 |
| val | history_events_in_sample | 2499547 |
| val | empty_history_share | 0.0135 |
| val | missing_item_embedding_share | 1.54e-04 |
| val | missing_history_embedding_share | 0.1421 |
| val | target_rate | 0.0158 |
| val | feeds_without_positives | 0 |
| val | positives_per_feed_mean | 1.5242 |
| val | positives_per_feed_max | 97 |
| val | zero_user_embedding_share | 0.0142 |
| val | duplicate_pairs_in_sample | 0 |
| test | feeds | 28595 |
| test | candidates_in_sample | 2904806 |
| test | history_events_in_sample | 4973106 |
| test | empty_history_share | 0.0086 |
| test | missing_item_embedding_share | 1.57e-04 |
| test | missing_history_embedding_share | 0.1404 |
| test | zero_user_embedding_share | 0.0029 |
| test | duplicate_pairs_in_sample | 0 |

![Доля NaN по фичам (val)](../figures/15_feature_missingness.png)


## 2. Target

| split | feeds | candidates | positives | target_rate | ci95_low | ci95_high | positives_per_feed_mean | positives_per_feed_median | positives_per_feed_max | feeds_without_positives |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 245542 | 19112365 | 424588 | 0.0222 | 0.0221 | 0.0223 | 1.7292 | 1 | 151 | 0 |
| val | 14423 | 1389971 | 21983 | 0.0158 | 0.0156 | 0.0160 | 1.5242 | 1 | 97 | 0 |


### Target rate по размеру ленты

| feed_size_bin | feeds | candidates | positives | target_rate | ci95_low | ci95_high | positives_per_feed | split |
|---|---|---|---|---|---|---|---|---|
| 5-20 | 64845 | 747514 | 79831 | 0.1068 | 0.1061 | 0.1075 | 1.2311 | train |
| 21-50 | 61998 | 2065858 | 94041 | 0.0455 | 0.0452 | 0.0458 | 1.5168 | train |
| 51-100 | 49669 | 3601016 | 90227 | 0.0251 | 0.0249 | 0.0252 | 1.8166 | train |
| 101-200 | 41653 | 5937636 | 88750 | 0.0149 | 0.0148 | 0.0150 | 2.1307 | train |
| 201-300 | 27377 | 6760341 | 71739 | 0.0106 | 0.0105 | 0.0107 | 2.6204 | train |
| 5-20 | 2693 | 31487 | 3044 | 0.0967 | 0.0935 | 0.1000 | 1.1303 | val |
| 21-50 | 3286 | 110637 | 4252 | 0.0384 | 0.0373 | 0.0396 | 1.2940 | val |
| 51-100 | 3138 | 228952 | 4613 | 0.0201 | 0.0196 | 0.0207 | 1.4700 | val |
| 101-200 | 2985 | 425470 | 5111 | 0.0120 | 0.0117 | 0.0123 | 1.7122 | val |
| 201-300 | 2321 | 593425 | 4963 | 0.0084 | 0.0081 | 0.0086 | 2.1383 | val |

![Target rate по размеру ленты (train)](../figures/05_target_by_feed_size.png)

![Train vs val: размер ленты](../figures/07_target_by_feed_size_split.png)


### Target rate по длине истории

| history_bin | feeds | candidates | positives | target_rate | ci95_low | ci95_high | positives_per_feed | split |
|---|---|---|---|---|---|---|---|---|
| 0 | 2693 | 223844 | 3686 | 0.0165 | 0.0159 | 0.0170 | 1.3687 | train |
| 1-15 | 7687 | 579138 | 11030 | 0.0190 | 0.0187 | 0.0194 | 1.4349 | train |
| 16-63 | 21130 | 1583297 | 31935 | 0.0202 | 0.0200 | 0.0204 | 1.5114 | train |
| 64-127 | 32954 | 2456186 | 52672 | 0.0214 | 0.0213 | 0.0216 | 1.5983 | train |
| 128-255 | 76914 | 6023899 | 135922 | 0.0226 | 0.0224 | 0.0227 | 1.7672 | train |
| 256 | 104164 | 8246001 | 189343 | 0.0230 | 0.0229 | 0.0231 | 1.8177 | train |
| 0 | 194 | 19440 | 229 | 0.0118 | 0.0104 | 0.0134 | 1.1804 | val |
| 1-15 | 454 | 44239 | 578 | 0.0131 | 0.0120 | 0.0142 | 1.2731 | val |
| 16-63 | 1306 | 121562 | 1769 | 0.0146 | 0.0139 | 0.0152 | 1.3545 | val |
| 64-127 | 2277 | 225292 | 3539 | 0.0157 | 0.0152 | 0.0162 | 1.5542 | val |
| 128-255 | 6016 | 576284 | 9317 | 0.0162 | 0.0158 | 0.0165 | 1.5487 | val |
| 256 | 4176 | 403154 | 6551 | 0.0162 | 0.0159 | 0.0166 | 1.5687 | val |

![Target rate по длине истории (train)](../figures/06_target_by_history.png)

![Train vs val: длина истории](../figures/08_target_by_history_split.png)


### Позитивы на ленту

![Доля лент по числу позитивов (log scale)](../figures/09_positives_per_feed.png)


### Категории

| split | category_id | candidates | positives | target_rate | ci95_low | ci95_high |
|---|---|---|---|---|---|---|
| train | 13 | 260765 | 6894 | 0.0264 | 0.0258 | 0.0271 |
| train | 2 | 191888 | 5013 | 0.0261 | 0.0254 | 0.0268 |
| train | 3 | 166792 | 3831 | 0.0230 | 0.0223 | 0.0237 |
| train | 50 | 155761 | 2543 | 0.0163 | 0.0157 | 0.0170 |
| train | 6 | 118590 | 2439 | 0.0206 | 0.0198 | 0.0214 |
| train | 7 | 106050 | 2318 | 0.0219 | 0.0210 | 0.0228 |
| train | 48 | 81588 | 1861 | 0.0228 | 0.0218 | 0.0239 |
| train | 10 | 78831 | 2077 | 0.0263 | 0.0253 | 0.0275 |
| train | 15 | 72377 | 1971 | 0.0272 | 0.0261 | 0.0284 |
| train | 11 | 50942 | 1097 | 0.0215 | 0.0203 | 0.0228 |
| train | 16 | 49173 | 1131 | 0.0230 | 0.0217 | 0.0244 |
| train | 21 | 43927 | 996 | 0.0227 | 0.0213 | 0.0241 |
| train | 8 | 43580 | 783 | 0.0180 | 0.0168 | 0.0193 |
| train | 23 | 43015 | 802 | 0.0186 | 0.0174 | 0.0200 |
| train | 29 | 36911 | 920 | 0.0249 | 0.0234 | 0.0266 |

![Target rate по категориям](../figures/10_target_by_category.png)

![Частоты категорий](../figures/12_category_frequency.png)


### По дням

![Target rate по дням (train)](../figures/04_target_by_day.png)


## 3. Фичи

![ECDF f1–f5: train vs val vs test](../figures/11_f1_f5_histograms.png)

![Кандидаты на ленту](../figures/13_candidates_per_feed.png)

![Длина истории](../figures/14_history_length.png)

![Ключевые фичи модели](../figures/16_key_feature_histograms.png)


### Сводка по фичам (val, фрагмент)

| feature | mean | std | p50 | max | nan_share |
|---|---|---|---|---|---|
| h_max_t10 | 0.6701 | 0.1932 | 0.6833 | 1.0000 | 0.9296 |
| h_max_t9 | 0.5509 | 0.1767 | 0.5444 | 0.9992 | 0.6022 |
| h_max_s5 | 0.5504 | 0.1731 | 0.5426 | 0.9982 | 0.6001 |
| h_max_t8 | 0.5396 | 0.1766 | 0.5270 | 0.9986 | 0.4945 |
| h_max_s4 | 0.5797 | 0.1812 | 0.5760 | 0.9990 | 0.4655 |
| h_max_s3 | 0.5658 | 0.1772 | 0.5590 | 0.9995 | 0.4318 |
| h_max_t6 | 0.5647 | 0.1798 | 0.5555 | 0.9998 | 0.4143 |
| h_max_t5 | 0.5740 | 0.1790 | 0.5668 | 0.9998 | 0.3724 |
| h_max_t7 | 0.5892 | 0.1796 | 0.5889 | 0.9995 | 0.3501 |
| h_max_t4 | 0.6209 | 0.1743 | 0.6222 | 1.0000 | 0.2413 |
| h_max_t2 | 0.6728 | 0.1656 | 0.6831 | 1.0000 | 0.1639 |
| h_max_samecat | 0.7764 | 0.3978 | 0.8506 | 1.0000 | 0.1584 |
| h_max_t3 | 0.6655 | 0.1642 | 0.6734 | 1.0000 | 0.0999 |
| h_max_s2 | 0.6854 | 0.1645 | 0.6961 | 1 | 0.0780 |
| h_max_s0 | 0.7227 | 0.1540 | 0.7382 | 1.0000 | 0.0328 |
| h_max_t1 | 0.7841 | 0.1454 | 0.8100 | 1.0000 | 0.0304 |
| h_max_s1 | 0.7652 | 0.1512 | 0.7889 | 1.0000 | 0.0292 |
| h_top5 | 0.7599 | 0.1343 | 0.7781 | 1.0000 | 0.0246 |
| h_max8 | 0.6537 | 0.1737 | 0.6611 | 1.0000 | 0.0144 |
| h_centroid | 0.6643 | 0.1310 | 0.6750 | 0.9968 | 0.0142 |


### История: типы, источники, категории

**history__event_type**

| value | count | share |
|---|---|---|
| 1 | 23623267 | 0.5189 |
| 2 | 5301992 | 0.1165 |
| 3 | 4929639 | 0.1083 |
| 4 | 4231893 | 0.0930 |
| 5 | 1998454 | 0.0439 |
| 6 | 1869250 | 0.0411 |
| 7 | 1670725 | 0.0367 |
| 8 | 1158967 | 0.0255 |
| 9 | 541759 | 0.0119 |
| 10 | 199541 | 0.0044 |

**history__event_source**

| value | count | share |
|---|---|---|
| 0 | 17914175 | 0.3935 |
| 1 | 17077424 | 0.3751 |
| 2 | 7259593 | 0.1595 |
| 3 | 1020907 | 0.0224 |
| 4 | 877739 | 0.0193 |
| 5 | 452396 | 0.0099 |
| 6 | 363662 | 0.0080 |
| 7 | 340918 | 0.0075 |
| 8 | 68381 | 0.0015 |
| 9 | 42547 | 9.35e-04 |
| 10 | 37896 | 8.32e-04 |
| 11 | 28386 | 6.24e-04 |

**history__category_id**

| value | count | share |
|---|---|---|
| 13 | 6606473 | 0.1451 |
| 3 | 4543059 | 0.0998 |
| 2 | 4487379 | 0.0986 |
| 50 | 2718092 | 0.0597 |
| 6 | 2665963 | 0.0586 |
| 7 | 2170325 | 0.0477 |
| 10 | 2137363 | 0.0469 |
| 15 | 2086571 | 0.0458 |
| 48 | 1631869 | 0.0358 |
| 16 | 1325759 | 0.0291 |
| 11 | 1079996 | 0.0237 |
| 29 | 949220 | 0.0209 |

![Типы событий истории](../figures/44_history_event_types.png)

![Источники событий истории](../figures/45_history_event_sources.png)

![Категории истории](../figures/46_history_categories.png)


## 4. Корреляции и ассоциации

### Топ связей с target (val, сэмпл)

| feature | pearson | spearman | abs_pearson |
|---|---|---|---|
| feed_size | -0.0856 | -0.0822 | 0.0856 |
| h_max_rk | 0.0639 | 0.0638 | 0.0639 |
| h_top5_rk | 0.0630 | 0.0629 | 0.0630 |
| h_max_t1_rk | 0.0619 | 0.0619 | 0.0619 |
| dot_rk | 0.0615 | 0.0614 | 0.0615 |
| cos_rk | 0.0614 | 0.0614 | 0.0614 |
| h_max8_rk | 0.0609 | 0.0608 | 0.0609 |
| h_max8_dm | 0.0602 | 0.0591 | 0.0602 |

![Топ-20 |corr| с target](../figures/18_target_correlation.png)

![Топ-20 по mutual information](../figures/19_mutual_information.png)

![Корреляционная матрица топ-40 фич](../figures/17_corr_heatmap_top40.png)


### Коллинеарность (VIF)

| feature | vif | r2 |
|---|---|---|
| cat_cnt | 1000000000000 | 1 |
| cat_cnt_t1 | 1000000000000 | 1 |
| cat_cnt_t10 | 1000000000000 | 1 |
| cat_cnt_t2 | 1000000000000 | 1 |
| cat_cnt_t3 | 1000000000000 | 1 |
| cat_cnt_t4 | 1000000000000 | 1 |
| cat_cnt_t5 | 1000000000000 | 1 |
| cat_cnt_t6 | 1000000000000 | 1 |

> `cat_cnt` и `cat_cnt_t1..t10` линейно зависимы по построению: сумма событий по типам равна общему счёту. VIF для них практически бесконечен; для деревьев это не проблема, для линейных/нейросетевых моделей — да.

![VIF топ-20 без count-семейств (log10)](../figures/20_vif.png)


## 5. Сдвиг train / val / test

| feature | ks_train_val | ks_val_test | psi_train_val | psi_val_test |
|---|---|---|---|---|
| h_cnt_t1 | 0.2768 | 0.0093 | 1.2116 | 0.0016 |
| cc_mean | 0.1628 | 0.0074 | 0.1973 | 6.16e-04 |
| dot | 0.1542 | 0.0124 | 0.1268 | 0.0018 |
| cos | 0.1542 | 0.0124 | 0.1269 | 0.0018 |
| h_max32 | 0.1523 | 0.0015 | 0.1373 | 4.85e-05 |
| h_max_samecat | 0.1485 | 0.0030 | 0.1388 | 4.90e-05 |
| h_max | 0.1427 | 7.17e-04 | 0.1215 | 9.84e-06 |
| h_top5 | 0.1418 | 0.0015 | 0.1149 | 4.70e-05 |

![KS: train vs val](../figures/21_shift_ks_train_val.png)

![Распределения топ-4 сдвинутых фич](../figures/23_shift_distributions.png)

![Adversarial validation: важность фич](../figures/22_adversarial_importance.png)


**Adversarial AUC:**

| comparison | auc |
|---|---|
| train_vs_val | 0.8694 |
| val_vs_test | 0.7988 |

> AUC ~0.87 train vs val и ~0.80 val vs test: сплиты различимы даже по фичам. Val — лучший доступный аналог test, но идеальной заменой не является.


## 6. Сегменты

### NDCG по размеру ленты

| bucket | feeds | target_rate | ndcg | ndcg_ci95_low | ndcg_ci95_high |
|---|---|---|---|---|---|
| 5-20 | 2693 | 0.0967 | 0.5662 | 0.5571 | 0.5760 |
| 21-50 | 3286 | 0.0384 | 0.4095 | 0.4015 | 0.4172 |
| 51-100 | 3138 | 0.0201 | 0.3243 | 0.3182 | 0.3308 |
| 101-200 | 2985 | 0.0120 | 0.2806 | 0.2742 | 0.2866 |
| 201-300 | 2321 | 0.0084 | 0.2525 | 0.2469 | 0.2592 |

![NDCG по размеру ленты](../figures/24_ndcg_by_feed_size.png)


### NDCG по длине истории

| bucket | feeds | target_rate | ndcg | ndcg_ci95_low | ndcg_ci95_high |
|---|---|---|---|---|---|
| 0 | 194 | 0.0118 | 0.3706 | 0.3351 | 0.4058 |
| 1-15 | 454 | 0.0131 | 0.3922 | 0.3675 | 0.4149 |
| 16-63 | 1306 | 0.0146 | 0.3839 | 0.3700 | 0.3968 |
| 64-127 | 2277 | 0.0157 | 0.3728 | 0.3633 | 0.3826 |
| 128-255 | 6016 | 0.0162 | 0.3686 | 0.3628 | 0.3742 |
| 256 | 4176 | 0.0162 | 0.3577 | 0.3507 | 0.3646 |

![NDCG по длине истории](../figures/25_ndcg_by_history.png)


### NDCG по числу позитивов

| bucket | feeds | target_rate | ndcg | ndcg_ci95_low | ndcg_ci95_high |
|---|---|---|---|---|---|
| 1 | 10742 | 0.0119 | 0.3632 | 0.3583 | 0.3679 |
| 2 | 2217 | 0.0171 | 0.3665 | 0.3587 | 0.3742 |
| 3-5 | 1199 | 0.0237 | 0.3876 | 0.3786 | 0.3971 |
| 6+ | 265 | 0.0559 | 0.5015 | 0.4828 | 0.5214 |

![NDCG по числу позитивов](../figures/26_ndcg_by_positives.png)

![Распределение NDCG по лентам](../figures/27_ndcg_distribution.png)

![NDCG vs размер ленты](../figures/28_ndcg_vs_feed_size.png)


## 7. Эмбеддинги

| split | rows | dim | value_mean | value_std | norm_median | zero_vector_share |
|---|---|---|---|---|---|---|
| train | 81557944 | 128 | 7.3809 | 22.5673 | 256.0215 | 0 |
| val | 2516711 | 128 | 7.4022 | 22.5979 | 256.0215 | 0 |
| test | 4710948 | 128 | 7.4095 | 22.6090 | 256.0215 | 0 |

| split | feeds | norm_median | norm_p01 | norm_p99 | zero_share |
|---|---|---|---|---|---|
| train | 20000 | 256.0059 | 0 | 256.6885 | 0.0267 |
| val | 14423 | 256.0176 | 0 | 256.6983 | 0.0142 |
| test | 20000 | 256.0234 | 255.3194 | 256.6846 | 0.0029 |


### Косинусы по target

| target | n | mean | p01 | p10 | median | p90 | p99 |
|---|---|---|---|---|---|---|---|
| 0 | 1367988 | 0.4733 | 0 | 0.3453 | 0.4880 | 0.5912 | 0.6504 |
| 1 | 21983 | 0.5158 | 0 | 0.4077 | 0.5314 | 0.6157 | 0.6673 |

| target | n | mean | p01 | p10 | median | p90 | p99 |
|---|---|---|---|---|---|---|---|
| 0 | 1348456 | 0.8031 | 0.4177 | 0.6118 | 0.8281 | 0.9586 | 0.9909 |
| 1 | 21750 | 0.8709 | 0.5247 | 0.7349 | 0.8946 | 0.9780 | 0.9952 |

![Нормы item-эмбеддингов](../figures/29_embedding_norms.png)

![User-item и history cosine по target](../figures/30_cosine_by_target.png)

![PCA item-эмбеддингов](../figures/31_pca_item_embeddings.png)


### Ближайшие соседи

| metric | value |
|---|---|
| mean_top10_same_category | 0.7878 |
| median_top10_same_category | 0.9000 |
| random_baseline | 0.0557 |

![Category purity nearest neighbours](../figures/32_nn_category_purity.png)

> Item-эмбеддинги — unit-векторы ×256: норма ~256 у всех, `cos ≈ dot / 65536`. Соседи в 78,8% случаев той же категории против 5,6% случайного baseline.


## 8. Модель

![Feature importance (gain)](../figures/33_feature_importance.png)

![NDCG@k: модель vs выбранные бейзлайны](../figures/34_ndcg_at_k.png)

| score | k | ndcg | ci95_low | ci95_high |
|---|---|---|---|---|
| model | 1 | 0.0963 | 0.0919 | 0.1009 |
| model | 10 | 0.2405 | 0.2356 | 0.2455 |
| model | 30 | 0.3092 | 0.3046 | 0.3132 |
| f1 | 1 | 0.0645 | 0.0602 | 0.0690 |
| f1 | 10 | 0.1875 | 0.1826 | 0.1918 |
| f1 | 30 | 0.2579 | 0.2534 | 0.2618 |
| f3 | 1 | 0.0070 | 0.0057 | 0.0083 |
| f3 | 10 | 0.0869 | 0.0835 | 0.0896 |
| f3 | 30 | 0.1572 | 0.1537 | 0.1600 |
| cos | 1 | 0.0743 | 0.0696 | 0.0784 |
| cos | 10 | 0.2066 | 0.2021 | 0.2111 |
| cos | 30 | 0.2753 | 0.2711 | 0.2794 |
| dot | 1 | 0.0748 | 0.0702 | 0.0790 |
| dot | 10 | 0.2067 | 0.2020 | 0.2110 |
| dot | 30 | 0.2756 | 0.2713 | 0.2796 |
| h_max | 1 | 0.0759 | 0.0720 | 0.0794 |
| h_max | 10 | 0.2074 | 0.2029 | 0.2115 |
| h_max | 30 | 0.2769 | 0.2726 | 0.2803 |
| random | 1 | 0.0369 | 0.0338 | 0.0395 |
| random | 10 | 0.1358 | 0.1316 | 0.1389 |
| random | 30 | 0.2032 | 0.1989 | 0.2062 |

![CDF ранга лучшего позитива](../figures/35_positive_rank_cdf.png)

![ROC-кривая](../figures/36_roc_curve.png)

![Распределение скора по target](../figures/37_score_distribution.png)

![Permutation importance для NDCG](../figures/38_permutation_importance.png)

> Модель заметно лучше любого одиночного сигнала: NDCG@30 0.309 против 0.277 у `h_max` и 0.276 у `dot`/`cos`. Но ROC AUC всего 0.694 — скор плохо разделяет классы на уровне кандидата; выигрыш даёт именно внутрилентовое ранжирование.


## 9. Ошибки

| k | recall | ci95_low | ci95_high |
|---|---|---|---|
| 1 | 0.0791 | 0.0747 | 0.0833 |
| 5 | 0.2858 | 0.2782 | 0.2931 |
| 10 | 0.4245 | 0.4166 | 0.4325 |
| 20 | 0.5891 | 0.5814 | 0.5971 |
| 30 | 0.6895 | 0.6821 | 0.6971 |

![Recall@k по позитивам](../figures/39_topk_recall.png)

![Худшие ленты (zoom по NDCG)](../figures/40_worst_feeds.png)

![Позитивы вне top-30](../figures/41_missed_positives.png)

> В top-1 попадает только 7,9% позитивов, в top-10 — 42,4%, в top-30 — 68,9%. Худшие ленты — крупные (201–300 кандидатов) с одним позитивом: именно там сосредоточен основной проигрыш.


## 10. Эксперименты

| experiment | decision | val_ndcg | delta | delta_ci95 |
|---|---|---|---|---|
| E-20261114-blend-covis | accepted | 0.3794 | 0.0023 | [0.00059, 0.00385] |
| E-20261114-cb-covis | inconclusive | 0.3779 | 7.70e-04 | [-0.00132, 0.00281] |
| E-20261114-lgb-covis-unbiased | inconclusive | 0.3773 | 1.80e-04 | [-0.00175, 0.00214] |
| E-20261114-lgb-covis | accepted | 0.3771 | 0.0056 | [0.00337, 0.00798] |
| E-20261114-lgb-covis-s2 | inconclusive | 0.3767 | -4.00e-04 | [-0.00255, 0.00175] |

![Val NDCG по экспериментам](../figures/42_experiment_leaderboard.png)


### Модель vs простые скоры

| score | ndcg_at_30 | ci95_low | ci95_high |
|---|---|---|---|
| model | 0.3092 | 0.3048 | 0.3136 |
| h_max | 0.2769 | 0.2723 | 0.2809 |
| dot | 0.2756 | 0.2711 | 0.2799 |
| cos | 0.2753 | 0.2709 | 0.2796 |
| f1 | 0.2579 | 0.2537 | 0.2620 |
| f3 | 0.1572 | 0.1542 | 0.1601 |

| baseline | delta_mean | ci95_low | ci95_high | wins | losses | ties |
|---|---|---|---|---|---|---|
| f3 | 0.1520 | 0.1484 | 0.1555 | 9330 | 1193 | 3900 |
| f1 | 0.0513 | 0.0477 | 0.0547 | 6905 | 3646 | 3872 |
| cos | 0.0338 | 0.0302 | 0.0373 | 6268 | 4445 | 3710 |
| dot | 0.0336 | 0.0299 | 0.0371 | 6267 | 4440 | 3716 |
| h_max | 0.0323 | 0.0288 | 0.0361 | 6538 | 4179 | 3706 |

![Модель vs простые скоры @30](../figures/43_model_vs_baselines.png)


## 11. Выводы и рекомендации

1. **Основной сигнал — внутрилентовый контекст и история.** В важности модели доминируют `_dm`/`_rk`-версии f1/f5/h_max, а не сырые значения. Любую новую фичу проверять и в контекстной версии.

2. **Размер ленты надо учитывать везде.** Он одновременно меняет target rate, NDCG и состав test (39% лент >100 кандидатов). Все сравнения — по бакетам размера.

3. **`category_id` — потенциальная ловушка.** Он топ-1 по gain, но target rate по категориям сдвинут train→val; нужны сглаживание/удаление/проверка на private-подобной валидации.

4. **f1 и f3 дублируются (0,798).** Для деревьев это терпимо, для нейросетей — коллинеарность; f2 слабый, f4 нестабилен.

5. **История полезна, но разрежена.** `h_max`, `h_max_s1`, `h_max_samecat`, центроиды; редкие `h_max_t*`/`h_max_s*` — почти всегда NaN, не строить на них основную логику.

6. **Item-based сигналы переносятся лучше user-based:** 65% val-айтемов есть в train, пользователей — 32%. Item stats/covis оправданы; cold-start пользователей надо решать контентом и историей.

7. **Train/serve mismatch из-за негативов:** модель учится на ~32 кандидатах и 5,5% позитивов, а val — на ~96 и 1,6%. Стоит попробовать больше негативов/полные ленты для крупных feed_id и смотреть NDCG по размеру.

8. **Позиция — только для дебайасинга/сэмплинга.** `pos` как признак отклонён (H-002), усреднение по `pos` — inconclusive (H-007).

9. **Лучшее подтверждённое направление:** covis-признаки (0.3771) и блендинг (0.37939). Дальше — item stats + covis + бленд с CatBoost/NN, с проверкой по сегментам.

10. **Метрика шумная:** 14 423 ленты val, большинство — один позитив. Любой прирост <0.002–0.003 без CI считать недоказанным; смотреть парный bootstrap по лентам.


## 12. Артефакты

### CSV

- `adversarial_auc.csv`
- `adversarial_importance_train_val.csv`
- `adversarial_importance_val_test.csv`
- `bootstrap_deltas.csv`
- `category_freq.csv`
- `code_ranges.csv`
- `context_summary.csv`
- `corr_pearson.csv`
- `corr_spearman.csv`
- `corr_top_pairs.csv`
- `cosine_by_target.csv`
- `cramers_v.csv`
- `embedding_stats.csv`
- `error_feed_table.csv`
- `error_slices.csv`
- `experiment_summary.csv`
- `feature_importance.csv`
- `feature_summary.csv`
- `hard_negatives.csv`
- `history_cosine_by_target.csv`
- `history_event_distribution.csv`
- `inventory.csv`
- `model_auc.csv`
- `model_comparison.csv`
- `mutual_info.csv`
- `ndcg_at_k.csv`
- `ndcg_by_feed.csv`
- `nn_category_purity.csv`
- `null_rates.csv`
- `permutation_importance.csv`
- `positive_rank.csv`
- `positives_per_feed.csv`
- `quality_issues.csv`
- `schema.csv`
- `segment_stats.csv`
- `shift_ks.csv`
- `target_association.csv`
- `target_by_category.csv`
- `target_by_day.csv`
- `target_by_feed_size.csv`
- `target_by_feed_size_split.csv`
- `target_by_history.csv`
- `target_by_history_split.csv`
- `target_overall.csv`
- `topk_recall.csv`
- `user_embedding_stats.csv`
- `vif.csv`
- `worst_feeds.csv`

### Графики

- `01_split_sizes.png`
- `02_memmap_size.png`
- `04_target_by_day.png`
- `05_target_by_feed_size.png`
- `06_target_by_history.png`
- `07_target_by_feed_size_split.png`
- `08_target_by_history_split.png`
- `09_positives_per_feed.png`
- `10_target_by_category.png`
- `11_f1_f5_histograms.png`
- `12_category_frequency.png`
- `13_candidates_per_feed.png`
- `14_history_length.png`
- `15_feature_missingness.png`
- `16_key_feature_histograms.png`
- `17_corr_heatmap_top40.png`
- `18_target_correlation.png`
- `19_mutual_information.png`
- `20_vif.png`
- `21_shift_ks_train_val.png`
- `22_adversarial_importance.png`
- `23_shift_distributions.png`
- `24_ndcg_by_feed_size.png`
- `25_ndcg_by_history.png`
- `26_ndcg_by_positives.png`
- `27_ndcg_distribution.png`
- `28_ndcg_vs_feed_size.png`
- `29_embedding_norms.png`
- `30_cosine_by_target.png`
- `31_pca_item_embeddings.png`
- `32_nn_category_purity.png`
- `33_feature_importance.png`
- `34_ndcg_at_k.png`
- `35_positive_rank_cdf.png`
- `36_roc_curve.png`
- `37_score_distribution.png`
- `38_permutation_importance.png`
- `39_topk_recall.png`
- `40_worst_feeds.png`
- `41_missed_positives.png`
- `42_experiment_leaderboard.png`
- `43_model_vs_baselines.png`
- `44_history_event_types.png`
- `45_history_event_sources.png`
- `46_history_categories.png`