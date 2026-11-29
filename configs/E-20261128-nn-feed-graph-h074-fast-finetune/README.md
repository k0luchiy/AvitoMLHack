---
id: E-20261128-nn-feed-graph-h074-fast-finetune
hypothesis: H-074     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-fast-ple
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.38510        # written by tools/train.py
delta: 0.00086           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00074, 0.00234] # written by tools/train.py
---

# E-20261128-nn-feed-graph-h074-fast-finetune

## Гипотеза

H-074 — фаза 2: после pretrain на 06–16.09 дообучаем `256×4×8` на 17–19.09 с табличной
веткой и PLE. Проверяем, что двухфазная схема бьёт one-phase `v2-fast-ple`.

## Что меняется

Относительно `E-20261128-nn-feed-graph-v2-fast-ple`:
`init_weights="E-20261128-nn-feed-graph-h074-fast-pretrain"`, `lr=3e-4`, `max_steps=300000`,
`eval_every=25000`, `width=256`, `layers=4`, `heads=8`. `typed_edge_bias=False`, PLE on,
табличная ветка on, `eval_batch_feeds=64`, patience 8.

## Критерий успеха

До запуска: Δ val NDCG ≥ +0.001 к one-phase `v2-fast-ple` с нижней границей 95% CI > 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-29T05:02:59, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261128-nn-feed-graph-h074-fast-finetune`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38510** |
| val NDCG@10 | 0.26207 |
| val NDCG@30 | 0.33078 |
| лучший шаг | 50000 |
| train: лент / строк | 7,920,773 / 617,262,194 |
| признаков | 26 |
| время обучения, с | 30269 |
| Δ к `E-20261128-nn-feed-graph-v2-fast-ple` (95% CI) | +0.00086 [-0.00074, +0.00234] |

Срезы val NDCG:

- feed_size: 5-20: 0.5854 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4263 (3286), recall@30 0.966, miss@30 152, 51-100: 0.3458 (3138), recall@30 0.725, miss@30 1331, 101-300: 0.2812 (5306), recall@30 0.412, miss@30 6094
- history: 0: 0.3748 (194), recall@30 0.689, miss@30 77, 1-63: 0.3966 (1760), recall@30 0.749, miss@30 658, 64-255: 0.3882 (8293), recall@30 0.712, miss@30 4545, 256: 0.3746 (4176), recall@30 0.712, miss@30 2297
- n_pos_bin: 1: 0.3808 (10742), recall@30 0.756, miss@30 2617, 2: 0.3816 (2217), recall@30 0.647, miss@30 1563, 3: 0.3948 (726), recall@30 0.563, miss@30 952, 4+: 0.4490 (738), recall@30 0.492, miss@30 2445
<!-- results:end -->

## Выводы и решение

Завершено: **0.38510** @50k, Δ к one-phase `v2-fast-ple` **+0.00086**
(95% CI [−0.00074, +0.00234]). Критерий H-074 (Δ ≥ +0.001 и нижняя граница CI > 0)
не выполнен: прирост положительный, но статистически неотличим от нуля, поэтому решение
`inconclusive`. Модель сохранена и может идти в бленд как второй участник, но
двухфазный pretrain сам по себе не подтверждён. Early stop на 250k: после 50k val
проседал до 0.38393.
