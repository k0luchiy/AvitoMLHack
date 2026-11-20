---
id: E-20261121-posthoc-expected-pos
hypothesis: H-054
status: draft
owner: k0luchiy
created: 2026-11-21
baseline: E-20261116-blend-40-2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261121-posthoc-expected-pos

## Гипотеза

H-054 — Ожидаемое число позитивов как признак и router. `P(y=1)` как score не помог (H-041/H-047), но как признак ленты/router не проверялся. Проверяем router: `expected_pos = Σ P(y=1)` из OOF-предсказаний ленты.

## Что меняется

Нет обучения. `expected_pos` берётся из val-предсказаний `E-20261119-lgb-relevance`. Для лент с `expected_pos` ниже порога используется score stage2 (`E-20261116-cv-stage2-blend40`) вместо base (`E-20261116-blend-40-2`). Порог cross-fit по 5 фолдам пользователей. Код: `src/avito_rank/training/posthoc_router.py`.

Ограничение: проверяется только router-вариант; добавление `expected_pos` как признака при обучении — отдельная будущая работа.

## Критерий успеха (до запуска)

- router даёт Δ NDCG ≥ +0.001 к base с 95% CI > 0;
- либо значимый выигрыш на сегменте single-positive (`n_pos_bin=1`) без просадки на остальных;
- смотреть calibration `expected_pos` vs фактическое `n_pos`; реальные метки val в train не попадают.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
