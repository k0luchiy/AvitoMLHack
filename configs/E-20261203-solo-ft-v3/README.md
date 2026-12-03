---
id: E-20261203-solo-ft-v3
hypothesis: H-078     # from HYPOTHESES.md
status: done
owner: k0luchiy
created: 2026-12-03
baseline: E-20261202-solo-ft-fast256
decision: rejected
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.39092        # written by tools/train.py
delta: -0.00010          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00087, 0.00067] # written by tools/train.py
---

# E-20261203-solo-ft-v3

## Гипотеза

H‑078. Проверяем, улучшают ли фиксы покрытия и отключение прореживания истории качество Solo на лентах без истории.

## Что меняется

Наследуем fast256 и стартуем от `E-20261129-solo-pretrain` на 512 train-шардах. Выключаем `empty_hist_prob` и `hist_event_dropout`, включаем `nonzero_cf_coverage` и `mask_cf_on_empty_hist`. Сохраняем `hstu_min_denom=1.0` для старого претрейна. Имя задания Slurm `solo-ft-v3`, ориентир 3 ч на fast256.

## Критерий успеха

NDCG на `history=0` > 0.3545, полный val NDCG ≥ 0.39096 и рост на aged-val. На aged-val сравниваем с fast256 при одинаковых `eval_item_stats_until=2026-09-11` и `cf1-aged`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-03T05:56:12, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261203-solo-ft-v3`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.39092** |
| val NDCG@10 | 0.27050 |
| val NDCG@30 | 0.33807 |
| лучший шаг | 10000 |
| train: лент / строк | 3,682,272 / 287,031,729 |
| признаков | 26 |
| время обучения, с | 7991 |
| Δ к `E-20261202-solo-ft-fast256` (95% CI) | -0.00010 [-0.00087, +0.00067] |

Срезы val NDCG:

- feed_size: 5-20: 0.5934 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4340 (3286), recall@30 0.970, miss@30 133, 51-100: 0.3505 (3138), recall@30 0.734, miss@30 1296, 101-300: 0.2853 (5306), recall@30 0.427, miss@30 6000
- history: 0: 0.3501 (194), recall@30 0.726, miss@30 70, 1-63: 0.3995 (1760), recall@30 0.754, miss@30 647, 64-255: 0.3947 (8293), recall@30 0.722, miss@30 4438, 256: 0.3817 (4176), recall@30 0.717, miss@30 2274
- n_pos_bin: 1: 0.3867 (10742), recall@30 0.766, miss@30 2518, 2: 0.3860 (2217), recall@30 0.655, miss@30 1529, 3: 0.4026 (726), recall@30 0.562, miss@30 953, 4+: 0.4555 (738), recall@30 0.496, miss@30 2429
<!-- results:end -->

## Выводы и решение

Завершено: **0.39092** @10k, Δ к `solo-ft-fast256` **−0.00010** [−0.00087, +0.00067] — агрегат
в пределах шума, но критерий не выполнен: `val` ниже 0.39096, а `history=0` = **0.3501** против
0.3553 у fast256 и 0.3545 у базы. Отключение `empty_hist_prob`/`hist_event_dropout` и новые
cf-флаги не улучшили слабый срез, а слегка ухудшили его. Solo-бейзлайном остаётся
`E-20261202-solo-ft-fast256`. Время 2.22 ч.
