---
id: E-20261113-lgb-item-stats-s2
hypothesis: H-018     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: inconclusive     # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37088        # written by tools/train.py
delta: -0.00064          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00245, 0.00142] # written by tools/train.py
---

# E-20261113-lgb-item-stats-s2

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Вариант (б): item-stats с другим seed — участник усреднения по seed. Заодно показывает разброс item-stats
между seed, нужный для чтения H-019 (там seed 7 тоже дал +0.0015 к item-stats seed 42).

## Что меняется

Только seed: `experiment.seed=7` (выбор 40 негативов на ленту) и `model.params.seed=7` (бэггинг, feature_fraction).
Конфиг, признаки, строки — как у `E-20261113-lgb-item-stats` (seed 42).

## Критерий успеха

Это не проверка нового фактора: ожидаем Δ к item-stats ≈ 0 (CI включает 0). Решение по H-018 (б) принимается
экспериментом-смесью «item-stats seed 42 + seed 7», а здесь — inconclusive при |Δ| в пределах шума;
если |Δ| значимо отличается от 0 — разброс seed больше, чем считали, и это записывается в «Выводы».

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-13T23:30:25, commit `6d9ef4a`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261113-lgb-item-stats-s2`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37088** |
| val NDCG@10 | 0.24375 |
| val NDCG@30 | 0.31290 |
| лучший шаг | 400 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 127 |
| время обучения, с | 591 |
| Δ к `E-20261113-lgb-item-stats` (95% CI) | -0.00064 [-0.00245, +0.00142] |

Срезы val NDCG:

- feed_size: 5-20: 0.5682 (2693), 21-50: 0.4102 (3286), 51-100: 0.3304 (3138), 101-300: 0.2703 (5306)
- history: 0: 0.3678 (194), 1-63: 0.3910 (1760), 64-255: 0.3725 (8293), 256: 0.3594 (4176)
<!-- results:end -->

## Выводы и решение

- Seed 7: val NDCG **0.37088**, Δ к item-stats (seed 42) −0.00064 [−0.00245, +0.00142] — в пределах шума, как и
  ожидалось → **inconclusive** (не проверка фактора). Разброс между seed порядка ±0.001: одиночные Δ такого размера
  без второго seed не читаются.
- Для H-019 (по тем же `val_pred.parquet`, парный бутстреп): `E-20261113-lgb-position-unbiased-s2` к этому запуску
  при одинаковом seed 7 — **+0.00216** [+0.00035, +0.00399], p ≤ 0 = 0.012. С seed 42 было +0.00115 [−0.00062, +0.00302].
  Решения H-019 не меняем (критерий фиксировался к item-stats seed 42), но оба seed дают плюс, при одинаковом seed 7 —
  значимый; это довод взять `position_max` в базовый конфиг следующей серии — решает команда.
- Участник для усреднения по seed — смесь item-stats seed 42 + seed 7 отдельным экспериментом H-018.
