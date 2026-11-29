---
id: E-20261129-decoupled-lambda-ndcg
hypothesis: H-077
status: draft
owner: k0luchiy
created: 2026-11-29
baseline: E-20261128-nn-decoupled-v1
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
