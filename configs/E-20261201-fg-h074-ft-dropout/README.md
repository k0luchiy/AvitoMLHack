---
id: E-20261201-fg-h074-ft-dropout
hypothesis: H-082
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

# E-20261201-fg-h074-ft-dropout

## Гипотеза

H-082 — Структурный dropout в FeedGraph (узлы истории + рёбра + хабы).

## Почему и что меняется

В графе нет ни одной аугментации истории: все 256 событий и 54 хаба всегда доступны, поэтому модель переобучается на длинные/шумные истории. Добавляем dropout целых H-узлов, рёбер к истории и хабов — это ближайший аналог `hist_event_dropout`/`empty_hist_prob` у Solo.

Наследует `E-20261128-nn-feed-graph-h074-fast-finetune`: тот же `h074-fast-pretrain`, окно 17–19.09, seed 42, `lr=3e-4`, `modern_block=True`, PLE и табличная ветка. Меняются только структурные параметры графа; `eval_every=10000`, чтобы пик ловился на той же сетке, что и у 0.38510.

## Критерий успеха (до запуска)

- Δ ≥ **+0.001** к `0.38510` с нижней границей 95% CI > 0;
- `101–300` ≥ **0.2830** (уровень Decoupled-λ) и `history=0` ≥ 0.3748;
- нет просадки на `history=1–63`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
