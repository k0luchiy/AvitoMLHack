---
id: E-20261201-dec-lam-2win
hypothesis: H-077
status: abandoned
owner: k0luchiy
created: 2026-12-01
baseline: E-20261129-decoupled-lambda-ndcg
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-dec-lam-2win

## Гипотеза

H-077 — `Decoupled-λ` на двух окнах (`H-080` loader).

## Почему и что меняется

`Decoupled` даёт второй по величине доказанный вклад в ансамбль (+0.00108 внутри `all-diverse`, +0.00090 в парной смеси с `Solo`). Архитектура и лосс те же; единственное изменение — два честных окна `13–16.09` + `17–19.09`.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.3880 (+0.0004 к `decoupled-lambda-ndcg` 0.38765);
- рост `101–300` выше 0.2834 и сохранение `history=0` ≥ 0.3706.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Задача **не стартовала**: снята вместе с остальными 2-оконными при освобождении `tesla-a101`
под чужую `vasp_gpu` 02.12 в 02:39. Результата нет.
