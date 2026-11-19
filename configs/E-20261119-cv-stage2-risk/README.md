---
id: E-20261119-cv-stage2-risk
hypothesis: H-027     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-19
baseline: E-20261116-cv-stage2-blend40
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37097        # written by tools/train.py
delta: -0.00074          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00179, 0.00035] # written by tools/train.py
---

# E-20261119-cv-stage2-risk

## Гипотеза

H-027 — Вторая ступень на val: малый бустинг от скора смеси (`init_score`) (общее описание — в `HYPOTHESES.md`).

## Что меняется

Тот же second stage, что `E-20261116-cv-stage2-blend40`, но в признаки добавлен `stack__E-20261119-expected-loss-risk` — OOF `risk = P(loss>0) × severity`. База скора — `E-20261116-blend-40-2`; `cv.init_from` не меняется.

## Критерий успеха

Δ OOF val NDCG ≥ **+0.001** к `E-20261116-cv-stage2-blend40` (0.37172), нижняя граница 95% CI > 0. Если прироста нет — risk не добавляет к second stage.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-19T21:49:38, commit `6fccbda` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261119-cv-stage2-risk`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37097** |
| val NDCG@10 | 0.24523 |
| val NDCG@30 | 0.31307 |
| лучший шаг | 30 |
| train: лент / строк | 14,423 / 1,389,971 |
| признаков | 128 |
| время обучения, с | 190 |
| Δ к `E-20261116-cv-stage2-blend40` (95% CI) | -0.00074 [-0.00179, +0.00035] |

Срезы val NDCG:

- feed_size: 5-20: 0.5698 (2693), 21-50: 0.4092 (3286), 51-100: 0.3299 (3138), 101-300: 0.2706 (5306)
- history: 0: 0.3663 (194), 1-63: 0.3856 (1760), 64-255: 0.3728 (8293), 256: 0.3614 (4176)
<!-- results:end -->

## Выводы и решение

**Отклонено.** Вторая ступень с OOF `risk = P(loss>0) × severity` дала **0.37097** против 0.37172 у stage2 без risk: Δ **−0.00074** [−0.00179, +0.00035], CI включает 0. Критерий +0.001 не выполнен.

Risk-модель хорошо концентрирует loss (top-5% risk = 26.5% loss), но как **признак второй ступени** не добавляет: базовая модель и её признаки уже содержат большую часть этого сигнала, а risk может смещать деревья к train-специфичным ошибкам. Risk остаётся диагностикой, не признаком stage2.

**Все результаты — 40-шардовая база; val полный, OOF по пользователям.**
