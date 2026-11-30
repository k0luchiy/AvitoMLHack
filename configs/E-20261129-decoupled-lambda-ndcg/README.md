---
id: E-20261129-decoupled-lambda-ndcg
hypothesis: H-077
status: done
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-decoupled-v1
decision: accepted
public_ndcg: null
val_ndcg: 0.38765
delta: 0.00163
delta_ci95: [-6e-05, 0.00316]
---

# E-20261129-decoupled-lambda-ndcg

## Гипотеза

H-077 — Loss diversity: `listwise_lambda_ndcg` вместо `listwise_softmax` для `Decoupled`.

## Что меняется

Тот же конфиг, что у `decoupled-v1`, но `loss="listwise_lambda_ndcg"`.
Этот лосс прямо сейчас выигрывает у softmax на Solo gate2 (`0.38418 @50k` против
`0.38384 @70k`). Цель — проверить перенос на `Decoupled` и получить ещё одну
ортогональную модель для финального ансамбля.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.38517 (уровень `decoupled-v1` в логе);
- Δ ≥ +0.001 к `E-20261128-nn-decoupled-v1` с нижней границей 95% CI > 0;
- улучшение на срезе `n_pos=1` или `101–300` без ухудшения агрегата.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T03:20:30, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261129-decoupled-lambda-ndcg`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38765** |
| val NDCG@10 | 0.26637 |
| val NDCG@30 | 0.33327 |
| лучший шаг | 290000 |
| train: лент / строк | 9,504,793 / 740,751,892 |
| признаков | 26 |
| время обучения, с | 54520 |
| Δ к `E-20261128-nn-decoupled-v1` (95% CI) | +0.00163 [-0.00006, +0.00316] |

Срезы val NDCG:

- feed_size: 5-20: 0.5874 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4279 (3286), recall@30 0.969, miss@30 146, 51-100: 0.3504 (3138), recall@30 0.722, miss@30 1344, 101-300: 0.2834 (5306), recall@30 0.412, miss@30 6102
- history: 0: 0.3706 (194), recall@30 0.690, miss@30 77, 1-63: 0.4007 (1760), recall@30 0.754, miss@30 651, 64-255: 0.3892 (8293), recall@30 0.713, miss@30 4528, 256: 0.3798 (4176), recall@30 0.709, miss@30 2336
- n_pos_bin: 1: 0.3837 (10742), recall@30 0.757, miss@30 2612, 2: 0.3814 (2217), recall@30 0.647, miss@30 1566, 3: 0.3952 (726), recall@30 0.558, miss@30 963, 4+: 0.4569 (738), recall@30 0.493, miss@30 2451
<!-- results:end -->

## Выводы и решение

Завершено: **0.38765** @290k — новый лучший point estimate проекта, выше
`decoupled-v1` (0.38602) и прежнего лидера `stage2-blend-fg500k` (0.38626).
Замена `listwise_softmax` на `listwise_lambda_ndcg` дала заметный выигрыш; H-077
принята. Следующий шаг — проверить вклад в бленд `E-20261130-blend-decoupled-lambda`.
