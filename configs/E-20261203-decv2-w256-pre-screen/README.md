---
id: E-20261203-decv2-w256-pre-screen
hypothesis: H-081     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-12-03
baseline: E-20261203-decv2-w192-pre-screen
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-decv2-w256-pre-screen

## Гипотеза

H‑081. Проверяем, улучшает ли ширина 256 контентный бэкбон Decoupled v2.

## Что меняется

Тот же протокол и 512 train-шардов, что у `E-20261203-decv2-w192-pre-screen`. Ширина 256, восемь голов. Имя задания Slurm `decv2-w256-pre-screen`, ориентир 3 ч на A100.

## Критерий успеха

Среди прогонов с NDCG на `history=0` ≥ 0.368 выбираем максимальный полный val NDCG. Победителя продолжаем до 50 000 шагов по протоколу [w192](../E-20261203-decv2-w192-pre-screen/README.md).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Ожидает запуска.
