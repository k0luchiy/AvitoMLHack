---
id: E-20261203-blend-all-diverse-cv
hypothesis: H-086
status: done
owner: k0luchiy
created: 2026-12-03
baseline: E-20261130-blend-all-diverse
decision: inconclusive # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.39251        # written by tools/train.py
delta: 0.00052           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00012, 0.00117] # written by tools/train.py
---

# E-20261203-blend-all-diverse-cv

## Гипотеза

H-086. `solo-val-cv` — лучший Solo на полном `val` (**0.39132** против 0.39102 у
`solo-ft-fast256`) с положительной дельтой на честном `aged-val` (+0.00034), а его
предсказания — среднее пяти fold-моделей, поэтому менее шумные. Замена в бленде
`solo-finetune-v2` (0.39096) на `solo-val-cv` при тех же весах должна улучшить и val,
и aged-val.

## Что меняется

Один слот в `E-20261130-blend-all-diverse`: `solo-finetune-v2` (вес 0.45) заменён на
`E-20261203-solo-val-cv`. Остальные пять участников и все веса — без изменений:

| Участник | Вес |
|---|---:|
| `E-20261203-solo-val-cv` | 0.45 |
| `E-20261129-decoupled-lambda-ndcg` | 0.18 |
| `E-20261129-solo-pretrain` | 0.10 |
| `E-20261128-nn-feed-graph-h074-fast-finetune` | 0.10 |
| `E-20261124-blend-top3` | 0.10 |
| `E-20261128-nn-decoupled-v1` | 0.07 |

## Критерий успеха

val NDCG ≥ **0.3924** и aged-val ≥ **0.3918**, нижняя граница 95% CI парного бутстрепа
к `E-20261130-blend-all-diverse` > 0. Aged-val считается с
`data.eval_item_stats_until=2026-09-11` и `data.extra_feature_versions=["cf1-aged"]`
по OOF-предсказанию `solo-val-cv`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-03T19:12:09, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261203-blend-all-diverse-cv`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.39251** |
| val NDCG@10 | 0.27269 |
| val NDCG@30 | 0.33986 |
| участники смеси (веса) | `E-20261203-solo-val-cv` (0.45), `E-20261129-solo-pretrain` (0.1), `E-20261129-decoupled-lambda-ndcg` (0.18), `E-20261128-nn-decoupled-v1` (0.07), `E-20261128-nn-feed-graph-h074-fast-finetune` (0.1), `E-20261124-blend-top3` (0.1) |
| Δ к `E-20261130-blend-all-diverse` (95% CI) | +0.00052 [-0.00012, +0.00117] |

Срезы val NDCG:

- feed_size: 5-20: 0.5963 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4340 (3286), recall@30 0.971, miss@30 130, 51-100: 0.3538 (3138), recall@30 0.737, miss@30 1281, 101-300: 0.2863 (5306), recall@30 0.428, miss@30 5975
- history: 0: 0.3631 (194), recall@30 0.726, miss@30 70, 1-63: 0.4055 (1760), recall@30 0.762, miss@30 628, 64-255: 0.3950 (8293), recall@30 0.723, miss@30 4417, 256: 0.3834 (4176), recall@30 0.717, miss@30 2271
- n_pos_bin: 1: 0.3886 (10742), recall@30 0.766, miss@30 2513, 2: 0.3861 (2217), recall@30 0.658, miss@30 1517, 3: 0.4019 (726), recall@30 0.569, miss@30 939, 4+: 0.4590 (738), recall@30 0.500, miss@30 2417
<!-- results:end -->

## Выводы и решение

**val: 0.39251** — лучший результат на полном `val` среди всех систем (выше `stage2-all-diverse`
0.39229), Δ к `blend-all-diverse` **+0.00052** [−0.00012, +0.00117], `p_le_0 = 0.051`:
прирост на границе значимости.

**Честный aged-val:** **0.39152** против 0.39139 у `blend-all-diverse` (+0.00012,
95% CI [−0.00047, +0.00072]) и против **0.39201** у `stage2-all-diverse`. Абсолютный гейт
0.3918 не пройден, aged-дельта в пределах шума.

**Решение: inconclusive.** Замена слота `solo-finetune-v2` → `solo-val-cv` даёт лучший val,
но на состаренном val выигрыш исчезает, а `stage2-all-diverse` остаётся лучше на aged-val и
уже проверен на public LB (0.38272). Для финального сабмита по-прежнему предпочтителен Stage2;
`blend-all-diverse-cv` — кандидат на контрольный public-сабмит, если нужно проверить перенос
именно val-оптимальной смеси (ожидание public ≈ 0.3828…0.3833 при той же поправке −0.0041,
что у бленда без CV).

