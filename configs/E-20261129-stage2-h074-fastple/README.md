---
id: E-20261129-stage2-h074-fastple
hypothesis: H-076
status: draft
owner: k0luchiy
created: 2026-11-29
baseline: E-20261129-blend-h074-fastple
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261129-stage2-h074-fastple

## Гипотеза

H-076 — Stage2 (5-fold OOF, 400 раундов) поверх обновлённого бленда трёх семейств.

## Что меняется

Тот же протокол H-027/H-076: 5 фолдов, `init_score` из `E-20261129-blend-h074-fastple`,
seed 0, 400 раундов с ранним остановом. Никаких новых весов, подобранных на val.

## Критерий успеха (до запуска)

- Δ ≥ +0.001 к `E-20261129-blend-h074-fastple` с нижней границей 95% CI > 0;
- `n_pos=1` и `101–300` без регресса.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
