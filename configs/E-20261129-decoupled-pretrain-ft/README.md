---
id: E-20261129-decoupled-pretrain-ft
hypothesis: H-077
status: done
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-decoupled-v1
decision: inconclusive
public_ndcg: null
val_ndcg: 0.38558
delta: -0.00044
delta_ci95: [-0.00233, 0.00114]
---

# E-20261129-decoupled-pretrain-ft

## Гипотеза

H-077 — H-077 v2, фаза 2: finetune `Decoupled` с весами контентного претрейна на 17–19.09.

## Что меняется

`init_weights="E-20261129-decoupled-pretrain"`, `backbone_lr_mult=0.2`,
`lr=3e-4`, табличная/PLE-ветка включается с нуля (strict=False), `max_steps=200000`,
`checkpoints/`. Сравнение — с one-phase `decoupled-v1` (0.38517 @210k, модель потеряна
из-за старого таймаута).

## Критерий успеха (до запуска)

- val NDCG ≥ 0.38517 (уровень старого one-phase `decoupled-v1` в логе);
- Δ ≥ +0.001 к `E-20261128-nn-decoupled-v1` с нижней границей 95% CI > 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T09:05:08, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261129-decoupled-pretrain-ft`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38558** |
| val NDCG@10 | 0.26423 |
| val NDCG@30 | 0.33066 |
| лучший шаг | 60000 |
| train: лент / строк | 4,435,561 / 345,653,892 |
| признаков | 26 |
| время обучения, с | 27280 |
| Δ к `E-20261128-nn-decoupled-v1` (95% CI) | -0.00044 [-0.00233, +0.00114] |

Срезы val NDCG:

- feed_size: 5-20: 0.5886 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4273 (3286), recall@30 0.969, miss@30 141, 51-100: 0.3440 (3138), recall@30 0.720, miss@30 1362, 101-300: 0.2813 (5306), recall@30 0.405, miss@30 6130
- history: 0: 0.3684 (194), recall@30 0.696, miss@30 77, 1-63: 0.3940 (1760), recall@30 0.737, miss@30 687, 64-255: 0.3877 (8293), recall@30 0.710, miss@30 4557, 256: 0.3786 (4176), recall@30 0.709, miss@30 2312
- n_pos_bin: 1: 0.3809 (10742), recall@30 0.753, miss@30 2657, 2: 0.3815 (2217), recall@30 0.645, miss@30 1575, 3: 0.3983 (726), recall@30 0.563, miss@30 952, 4+: 0.4540 (738), recall@30 0.491, miss@30 2449
<!-- results:end -->

## Выводы и решение

Завершено: **0.38558** @60k, Δ к one-phase `decoupled-v1` **−0.00044**
[−0.00233, +0.00114]. Двухфазная схема не улучшила one-phase результат; решение
`inconclusive`. One-phase `decoupled-v1` (0.38602) остаётся сильнее.
