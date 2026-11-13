---
id: E-20261114-blend-3-nn
hypothesis: H-006     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-blend-stats-feeds-posbias
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261114-blend-3-nn

## Гипотеза

H-006 — Нейросеть «история + кандидаты» (трансформер, кандидаты видят историю и друг друга, ListMLE) (общее описание — в `HYPOTHESES.md`).
Основной эффект H-006: нейросеть видит сами эмбеддинги истории и кандидатов, её ошибки должны слабо
коррелировать с бустингами, поэтому прирост ожидается в смеси, а не в одиночку.

## Что меняется

Ничего не обучается: среднее z-скоров внутри ленты с равными весами (по 0.25) — три участника принятой смеси
`E-20261113-blend-stats-feeds-posbias` и `E-20261114-nn-history`. Состав и веса зафиксированы до окончания обучения сети.

## Критерий успеха

Baseline — трёхмодельная смесь `E-20261113-blend-stats-feeds-posbias` (0.37422). Принимаем, если Δ ≥ +0.002 и
нижняя граница 95% CI > 0; Δ > 0 с CI через 0 — inconclusive; Δ < 0 с CI ниже 0 — rejected.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
