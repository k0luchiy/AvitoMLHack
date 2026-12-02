---
id: E-20261202-dec-lam-fast128
hypothesis: H-083
status: draft
owner: k0luchiy
created: 2026-12-02
baseline: E-20261129-decoupled-lambda-ndcg
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261202-dec-lam-fast128

## Гипотеза

H-083 — Калибровочный бейзлайн быстрого режима для `Decoupled-λ` (`B=128`, `ema=0.9980`, `lr=1e-3`).

## Что меняется

Ускоренный в 4× по батчу (`32 → 128`) вариант нашего #2 семейства (`decoupled-lambda-ndcg`, 0.38765): 50k×128 = 6.4M лент, `eval_every=2500`, `warmup=500`, `ema=0.9980`.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.3865** (сопоставимо с `0.38765` на 200k×32 лент);
- время обучения ≤ **6 ч** на A100 (≥ 2× быстрее 15 ч);
- сохранение сильного `history=0` (≥ 0.369).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
