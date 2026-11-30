---
id: E-20261201-dec-w256-lambda
hypothesis: H-077
status: draft
owner: k0luchiy
created: 2026-12-01
baseline: E-20261129-decoupled-lambda-ndcg
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-dec-w256-lambda

## Гипотеза

H-077 — Масштаб `Decoupled`: width 192→256, heads 6→8.

## Почему и что меняется

`Decoupled` (0.38765) — второе семейство по вкладу в ансамбль, но обучено на `width=192`. Проверяем, даёт ли масштаб 256×8 при том же лоссе, окне, seed и бюджете.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.3890 и Δ ≥ +0.001 к `0.38765` с нижней границей 95% CI > 0;
- рост `101–300` выше 0.2834.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
