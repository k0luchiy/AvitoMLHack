---
id: E-20261119-nn-multitask-listmle
hypothesis: H-042     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-19
baseline: 
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.35482        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261119-nn-multitask-listmle

## Гипотеза

H-042 — Multi-task NN: ListMLE + BCE (общее описание — в `HYPOTHESES.md`).

## План

- `NNRanker(multitask=True)`, `loss="listmle"`, `prob_weight=0.1`;
- 8 train-шардов, 600 шагов, CPU smoke; полный запуск требует GPU;
- сохраняются `val_pred.parquet` (ranking) и `prob_pred.parquet` (P(y=1));
- сравнить smoke NDCG и качество вероятностной головы.

## Критерий успеха

Smoke должен обучить обе головы без ошибок и дать конечные score/probability. NDCG этого smoke не сравнивается с 40/170-шардовыми baseline; это проверка архитектуры. Для полноценного вывода нужен GPU-запуск.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-19T23:02:26, commit `c66d909` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261119-nn-multitask-listmle`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.35482** |
| val NDCG@10 | 0.22283 |
| val NDCG@30 | 0.29308 |
| лучший шаг | 400 |
| train: лент / строк | 19,200 / 1,505,135 |
| признаков | 12 |
| время обучения, с | 1381 |

Срезы val NDCG:

- feed_size: 5-20: 0.5510 (2693), 21-50: 0.3948 (3286), 51-100: 0.3108 (3138), 101-300: 0.2565 (5306)
- history: 0: 0.3214 (194), 1-63: 0.3598 (1760), 64-255: 0.3589 (8293), 256: 0.3462 (4176)
<!-- results:end -->

## Выводы и решение

Smoke (C-режим) прошёл: обе головы обучились, `val_pred.parquet` и `prob_pred.parquet` сохранены.

- val NDCG: **0.35482**, лучший шаг **400**;
- probability head: range **0.0200–0.0259**, Brier **0.01561**, ECE **0.00669**, AUC **0.5778**;
- все вероятности попали в один 5%-бакет, то есть голова почти не различает кандидатов;
- это **8-шардовый CPU smoke**, не сравнимый с 40/170-шардовыми baseline; вывод об NDCG делать нельзя.

Архитектурно multi-task работает, но вероятностная голова недообучена/почти константна. Нужен полноценный GPU-запуск, больше шагов, `prob_weight`/калибровка и, возможно, отдельный вход для probability head. Для ListNet smoke NDCG чуть выше, чем у ListMLE, но это не статистический вывод.

**Все результаты — smoke, 8 train-шардов.**
