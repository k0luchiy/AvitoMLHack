---
id: E-20261121-error-aware-weight
hypothesis: H-056
status: draft
owner: k0luchiy
created: 2026-11-21
baseline: E-20261116-lgb-item-stats-40
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261121-error-aware-weight

## Гипотеза

H-056 — Error-aware sample weights / обучение на высоко-ошибочных лентах. Error anatomy показал, что худшие ленты — крупные single-positive с позитивом вне top-30; равное обучение на всех лентах может быть неэффективно.

## Что меняется

Базовый конфиг `E-20261116-lgb-item-stats-40`. Веса строк: OOF(base) на train (5 фолдов по пользователям, 100 раундов) → per-feed NDCG-loss → вес `1 + 1.0·[feed в топ-20% loss]`. Никакие val-метки в веса не попадают. Код: `src/avito_rank/training/runner.py::_oof_train_weights`, `weights.py`.

## Критерий успеха (до запуска)

- улучшение NDCG на high-error сегментах (крупные, single-positive, `miss@30`);
- маленькие/лёгкие ленты не проседают с CI < 0;
- общий Δ val NDCG ≥ +0.001, 95% CI не включает 0.

Дополнительно: время (5 OOF-обучений + финальное).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
