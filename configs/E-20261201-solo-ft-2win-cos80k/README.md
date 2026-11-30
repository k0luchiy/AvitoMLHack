---
id: E-20261201-solo-ft-2win-cos80k
hypothesis: H-080
status: draft
owner: k0luchiy
created: 2026-12-01
baseline: E-20261201-solo-ft-2win
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-solo-ft-2win-cos80k

## Гипотеза

H-080 — Два окна + быстрое cosine-расписание (80k).

## Почему и что меняется

Комбинация двух находок: 2-оконный поток данных и короткое cosine. 80k даёт данным шанс, но не растягивает обучение на 15 ч.

## Критерий успеха (до запуска)

- val NDCG ≥ 0.39100 и Δ ≥ 0 к полному 200k `solo-ft-2win`; при равенстве предпочесть 80k по времени;
- рост `101–300` выше 0.2857.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
