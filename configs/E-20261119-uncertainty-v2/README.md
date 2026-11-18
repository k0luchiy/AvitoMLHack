---
id: E-20261119-uncertainty-v2
hypothesis: H-038     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-19
baseline: E-20261116-lgb-item-stats-40
decision: accepted           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37055        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261119-uncertainty-v2

## Гипотеза

H-038 — Калиброванная уверенность v2: ошибка, top-k и лента (общее описание — в `HYPOTHESES.md`).

## Что меняется

Post-hoc uncertainty v2 поверх `E-20261116-blend-40-2`. Считаем `u = within-feed percentile(score)` и `r = target − u`. На 5 outer-фолдах по пользователям, с отдельной внутренней 20% калибровкой, проверяем:
- `error`: `P(|r| > 0.5)`, confidence = `1 − p`;
- `topk10`/`topk30`: `P(истинный позитив в top-k)`, confidence = `p`;
- `abs_error`: conformal 90%-граница `|r|`, confidence = `1 − upper`;
- `feed`: `P(feed NDCG-loss > 0.5)`, confidence = `1 − p`;
- `ensemble`: disagreement участников blend-40-2.

Ранжирование не меняется. Полные 5%-таблицы — в `uncertainty_v2_report.md`.

## Критерий успеха

Brier/ECE лучше константы; в высоком confidence меньше ошибок и NDCG-loss; conformal coverage 88–92%; top-k confidence монотонно связано с precision. Если монотонности нет — `inconclusive`/`rejected`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-19T04:48:39, commit `9bfec45`_

Base val NDCG: **0.37055**; base: `E-20261116-blend-40-2`.

| mode | errors | error rate | loss sum | mean loss | mean confidence | Brier | ECE | coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| error | 680,172 | 48.93% | 9078.61 | 0.0065 | 0.5105 | 0.0149 | 0.0004 | nan |
| topk10 | 1,381,882 | 99.42% | 9078.61 | 0.0065 | 0.0050 | 0.0054 | 0.0008 | nan |
| topk30 | 1,376,069 | 99.00% | 9078.61 | 0.0065 | 0.0092 | 0.0094 | 0.0009 | nan |
| abs_error | 680,172 | 48.93% | 9078.61 | 0.0065 | 0.4431 | nan | nan | 0.9000 |
| ensemble | 680,172 | 48.93% | 9078.61 | 0.0065 | 0.8829 | nan | nan | nan |
| feed | 11,209 | 77.72% | 9078.60 | 0.6295 | 0.2238 | nan | nan | nan |

Полные 5%-таблицы: `uncertainty_v2_report.md` и `uncertainty_v2_bins.csv`.
<!-- results:end -->

## Выводы и решение

**Основные режимы приняты, top-k/ensemble — нет.**

- **`error` — рабочий режим.** Brier **0.0149**, ECE **0.0004**, Spearman(confidence, error) **−0.736**. В бакете 95–100% ошибка **0.69%** и loss **2 370** из 9 079; в 0–5% — ошибка **98.2%** и loss **4 781**. Это именно то поведение, которое нужно: высокая confidence = мало ошибок и мало NDCG-loss.
- **`abs_error` — рабочий conformal-режим.** Coverage **90.0%** при номинале 90%, Spearman **−0.722**; высокая confidence соответствует низкой абсолютной ошибке.
- **`feed` — направление верное.** Spearman **−0.266**: высокая confidence связана с меньшим NDCG-loss; но confidence в основном 0–25%, нужна отдельная калибровка/порог.
- **`topk10`/`topk30` — не готовы.** Классы слишком редкие: почти все вероятности в 0–10%, всего два непустых 5%-бакета. Brier/ECE формально низкие из-за дисбаланса, но 5% шкала не работает; нужен `scale_pos_weight`/порог/другой target.
- **`ensemble` — не сработал.** Spearman **+0.163**: высокая согласованность моделей не означает меньшую ошибку.

Итог: для уверенности использовать **`P(|r| > 0.5)`** или **conformal `|r|`**, а не signed residual width. Top-k требует отдельной доработки, ensemble — нет.

**Все результаты — 40-шардовая база `blend-40-2`; val полный, OOF по пользователям.**
