---
id: E-20261201-solo-ft-softmax
hypothesis: H-078
status: done
owner: k0luchiy
created: 2026-12-01
baseline: E-20261130-solo-finetune-v2
decision: rejected
public_ndcg: null
val_ndcg: 0.39039
delta: -0.00057
delta_ci95: [-0.00117, 7e-05]
---

# E-20261201-solo-ft-softmax

## Гипотеза

H-078 — Loss-diversity внутри `Solo`: `listwise_softmax` вместо `listwise_lambda_ndcg`.

## Почему и что меняется

На `Decoupled` замена softmax → LambdaNDCG дала +0.00163; проверяем обратное направление на `Solo` при бюджете 60k. Цель — не побить Solo, а получить ортогональный по лоссу чекпоинт для финальной смеси.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.3880 и within-feed Spearman с `solo-finetune-v2` ≤ 0.93;
- добавление в фиксированный `all-diverse` (вес 0.10 вместо части Solo) даёт Δ ≥ +0.0003 с CI > 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-01T11:47:20, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261201-solo-ft-softmax`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.39039** |
| val NDCG@10 | 0.27032 |
| val NDCG@30 | 0.33769 |
| лучший шаг | 30000 |
| train: лент / строк | 3,760,625 / 293,055,937 |
| признаков | 26 |
| время обучения, с | 30751 |
| Δ к `E-20261130-solo-finetune-v2` (95% CI) | -0.00057 [-0.00117, +0.00007] |

Срезы val NDCG:

- feed_size: 5-20: 0.5927 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4327 (3286), recall@30 0.970, miss@30 138, 51-100: 0.3503 (3138), recall@30 0.737, miss@30 1288, 101-300: 0.2852 (5306), recall@30 0.428, miss@30 5982
- history: 0: 0.3527 (194), recall@30 0.716, miss@30 72, 1-63: 0.3995 (1760), recall@30 0.759, miss@30 637, 64-255: 0.3938 (8293), recall@30 0.721, miss@30 4434, 256: 0.3815 (4176), recall@30 0.719, miss@30 2265
- n_pos_bin: 1: 0.3858 (10742), recall@30 0.766, miss@30 2513, 2: 0.3866 (2217), recall@30 0.656, miss@30 1526, 3: 0.4025 (726), recall@30 0.562, miss@30 953, 4+: 0.4573 (738), recall@30 0.499, miss@30 2416
<!-- results:end -->

## Выводы и решение

Завершено: **0.39039** @30k, Δ **−0.00057** [−0.00117, +0.00007]. Добавление в `all-diverse`
10% вместо части Solo: **0.39201** против 0.39199 (Δ +0.00001 [−0.00018, +0.00020]).
Как loss-diversity не работает — чекпоинт слишком близок к `solo-finetune-v2`; rejected.
