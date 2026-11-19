---
id: E-20261119-nn-multitask-listnet
hypothesis: H-043     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-19
baseline: 
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.35642        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261119-nn-multitask-listnet

## Гипотеза

H-043 — Multi-task NN: ListNet + BCE (общее описание — в `HYPOTHESES.md`).

## План

- `NNRanker(multitask=True)`, `loss="listwise_softmax"`, `prob_weight=0.1`;
- 8 train-шардов, 600 шагов, CPU smoke; полный запуск требует GPU;
- сохраняются `val_pred.parquet` (ranking) и `prob_pred.parquet` (P(y=1));
- сравнить smoke NDCG и качество вероятностной головы.

## Критерий успеха

Smoke должен обучить обе головы без ошибок и дать конечные score/probability. NDCG этого smoke не сравнивается с 40/170-шардовыми baseline; это проверка архитектуры. Для полноценного вывода нужен GPU-запуск.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-19T23:27:17, commit `c66d909` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261119-nn-multitask-listnet`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.35642** |
| val NDCG@10 | 0.22597 |
| val NDCG@30 | 0.29425 |
| лучший шаг | 400 |
| train: лент / строк | 19,200 / 1,505,135 |
| признаков | 12 |
| время обучения, с | 1455 |

Срезы val NDCG:

- feed_size: 5-20: 0.5588 (2693), 21-50: 0.3914 (3286), 51-100: 0.3145 (3138), 101-300: 0.2568 (5306)
- history: 0: 0.3412 (194), 1-63: 0.3657 (1760), 64-255: 0.3594 (8293), 256: 0.3473 (4176)
<!-- results:end -->

## Выводы и решение

Smoke (D-режим) прошёл: обе головы обучились, `val_pred.parquet` и `prob_pred.parquet` сохранены.

- val NDCG: **0.35642**, лучший шаг **400**;
- probability head: range **0.0097–0.0490**, Brier **0.01556**, ECE **0.00606**, AUC **0.6161**;
- все вероятности попали в один 5%-бакет, то есть голова почти не различает кандидатов;
- это **8-шардовый CPU smoke**, не сравнимый с 40/170-шардовыми baseline; вывод об NDCG делать нельзя.

Архитектурно multi-task работает, но вероятностная голова недообучена/почти константна. Нужен полноценный GPU-запуск, больше шагов, `prob_weight`/калибровка и, возможно, отдельный вход для probability head. Для ListNet smoke NDCG чуть выше, чем у ListMLE, но это не статистический вывод.

**Все результаты — smoke, 8 train-шардов.**
