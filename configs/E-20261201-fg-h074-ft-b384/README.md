---
id: E-20261201-fg-h074-ft-b384
hypothesis: H-083
status: draft
owner: k0luchiy
created: 2026-12-01
baseline: E-20261128-nn-feed-graph-h074-fast-finetune
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-fg-h074-ft-b384

## Гипотеза

H-083 — large-batch обучение FeedGraph: `batch_feeds=384` с sqrt-масштабированием LR даёт тот же val NDCG при меньшем времени обучения.

## Почему и что меняется

Бенчмарк на 200 шагах: FeedGraph при `batch_feeds=64` даёт 161 лент/с, при 384 — **384 лент/с (2.38×)**. Меняется только батч и производные параметры при том же бюджете увиденных лент:

- `batch_feeds=384` (было 64), `max_steps=10000` (было 60000; 10k×384 = 60k×64);
- `lr=7.3e-4` (было 3e-4; ×sqrt(6));
- `warmup=500`, `eval_every=1650`;
- тот же `h074-fast-pretrain`, архитектура, seed 42, `modern_block=True`, PLE и табличная ветка; чекпоинты каждые 1500 шагов.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.38510** (`h074-fast-finetune`) с нижней границей 95% CI > 0;
- время обучения ≤ **50%** от baseline (~2.5 ч → ≤ 1.5 ч);
- `101–300` ≥ 0.2812 и `history=0` ≥ 0.3748.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
