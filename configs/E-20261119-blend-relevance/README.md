---
id: E-20261119-blend-relevance
hypothesis: H-041     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-19
baseline: E-20261116-blend-40-2
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37067        # written by tools/train.py
delta: 0.00012           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00157, 0.00184] # written by tools/train.py
---

# E-20261119-blend-relevance

## Гипотеза

H-041 — Relevance probability P(y=1) и её блендинг с base (общее описание — в `HYPOTHESES.md`).

## Что меняется

Смесь `E-20261119-lgb-relevance` (`P(y=1)`) и `E-20261116-blend-40-2` с равными весами; z-score внутри ленты. Ранжирование не переобучается.

## Критерий успеха

Δ blended NDCG ≥ **+0.001** к `E-20261116-blend-40-2`, нижняя граница 95% CI > 0. `P(y=1)` в одиночку — диагностика; важен прирост смеси. Если прироста нет — бинарная вероятность не добавляет к base.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-19T21:01:32, commit `445f3f5` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261119-blend-relevance`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37067** |
| val NDCG@10 | 0.24409 |
| val NDCG@30 | 0.31225 |
| участники смеси (веса) | `E-20261119-lgb-relevance` (0.5), `E-20261116-blend-40-2` (0.5) |
| Δ к `E-20261116-blend-40-2` (95% CI) | +0.00012 [-0.00157, +0.00184] |

Срезы val NDCG:

- feed_size: 5-20: 0.5723 (2693), 21-50: 0.4062 (3286), 51-100: 0.3295 (3138), 101-300: 0.2707 (5306)
- history: 0: 0.3704 (194), 1-63: 0.3836 (1760), 64-255: 0.3724 (8293), 256: 0.3618 (4176)
<!-- results:end -->

## Выводы и решение

**Отклонено.** Равная смесь `P(y=1)` + `blend-40-2` дала **0.37067** против 0.37055: Δ **+0.00012** [−0.00157, +0.00184], CI включает 0. Критерий +0.001 не выполнен.

`P(y=1)` само по себе сильное (0.36983 против 0.36703 у item-stats), но информация о вероятности релевантности уже почти полностью содержится в blend-40-2; равные веса не добавляют сигнала. Нужны взвешенная смесь, калибровка или использование `P(y=1)` как признака во второй ступени, а не простое усреднение.

**Все результаты — 40 train-шардов.**
