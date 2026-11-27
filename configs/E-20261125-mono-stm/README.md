---
id: E-20261125-mono-stm
hypothesis: H-058     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-25
baseline: E-20261125-mono-raw
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.36302        # written by tools/train.py
delta: -0.00042          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00085, 7e-05] # written by tools/train.py
---

# E-20261125-mono-stm

## Гипотеза

Проверяем, даёт ли нейроморфное кодирование истории прирост качества. Общее описание в `HYPOTHESES.md` (H-058).

## Что меняется

Включаем память. Она кодирует историю в токены памяти и выбранных событий. Seed, входы и бюджет обучения наследуются от контроля.

## Критерий успеха

На полном val Δ NDCG ≥ +0.001 к контролю с отдельными токенами истории, нижняя граница парного 95% CI выше нуля.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-27T10:33:30, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261125-mono-stm`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.36302** |
| val NDCG@10 | 0.23385 |
| val NDCG@30 | 0.30298 |
| лучший шаг | 5000 |
| train: лент / строк | 79,896 / 6,282,067 |
| признаков | 12 |
| время обучения, с | 6393 |
| Δ к `E-20261125-mono-raw` (95% CI) | -0.00042 [-0.00085, +0.00007] |

Срезы val NDCG:

- feed_size: 5-20: 0.5679 (2693), recall@30 1.000, miss@30 0, 21-50: 0.3989 (3286), recall@30 0.958, miss@30 187, 51-100: 0.3191 (3138), recall@30 0.667, miss@30 1553, 101-300: 0.2627 (5306), recall@30 0.364, miss@30 6542
- history: 0: 0.3574 (194), recall@30 0.704, miss@30 75, 1-63: 0.3723 (1760), recall@30 0.708, miss@30 751, 64-255: 0.3673 (8293), recall@30 0.683, miss@30 4909, 256: 0.3510 (4176), recall@30 0.674, miss@30 2547
- n_pos_bin: 1: 0.3587 (10742), recall@30 0.725, miss@30 2957, 2: 0.3573 (2217), recall@30 0.615, miss@30 1708, 3: 0.3695 (726), recall@30 0.520, miss@30 1045, 4+: 0.4363 (738), recall@30 0.462, miss@30 2572
<!-- results:end -->

## Выводы и решение

5k-результат **бюджетно ограничен**: лучший шаг — последний (5000). Solo **0.36302**, Δ к raw **−0.00042** [−0.00085, +0.00007];
STM-память не даёт выигрыша. Фиксированная смесь 0.8×`blend-top3` + 0.2×mono — **0.37805**,
Δ **−0.00150** [−0.00240, −0.00066]. `inconclusive`; запущен 10k-контроль.
