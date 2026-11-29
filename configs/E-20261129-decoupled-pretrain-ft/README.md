---
id: E-20261129-decoupled-pretrain-ft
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
