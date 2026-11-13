---
id: E-20261113-lgb-position-unbiased-s2
hypothesis: H-019     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: inconclusive     # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37304        # written by tools/train.py
delta: 0.00152           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00034, 0.00347] # written by tools/train.py
---

# E-20261113-lgb-position-unbiased-s2

## Гипотеза

H-019 — Позиционное смещение в функции потерь (unbiased LambdaRank), а не признаком (общее описание — в `HYPOTHESES.md`).
Повтор `E-20261113-lgb-position-unbiased` (+0.0012, CI включает 0) с другим seed: устойчив ли прирост
unbiased LambdaRank к случайности сэмплинга негативов и бэггинга.

## Что меняется

Конфиг родителя `E-20261113-lgb-position-unbiased` (`model.position_max=100`), меняются только seed:
`experiment.seed=7` (выбор 40 негативов на ленту) и `model.params.seed=7` (бэггинг, feature_fraction).
Сравнение — с `E-20261113-lgb-item-stats` (seed 42), как у родителя.

## Критерий успеха

H-019 подтверждается, если и здесь Δ к item-stats > 0 (при обоих seed прирост одного знака); принимаем при
Δ ≥ +0.002 и нижней границе 95% CI > 0. Δ ≤ 0 — прирост родителя считаем шумом seed (rejected/inconclusive).
Независимо от решения модель — кандидат в участники смеси H-018 (отдельным экспериментом).

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-13T23:17:29, commit `3bc94ec`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261113-lgb-position-unbiased-s2`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37304** |
| val NDCG@10 | 0.24693 |
| val NDCG@30 | 0.31508 |
| лучший шаг | 400 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 127 |
| время обучения, с | 592 |
| Δ к `E-20261113-lgb-item-stats` (95% CI) | +0.00152 [-0.00034, +0.00347] |

Срезы val NDCG:

- feed_size: 5-20: 0.5740 (2693), 21-50: 0.4118 (3286), 51-100: 0.3323 (3138), 101-300: 0.2711 (5306)
- history: 0: 0.3706 (194), 1-63: 0.3902 (1760), 64-255: 0.3752 (8293), 256: 0.3615 (4176)
<!-- results:end -->

## Выводы и решение

- Seed 7: val NDCG **0.37304**, Δ к item-stats **+0.00152** [−0.00034, +0.00347]; лучший шаг 400 (у seed 42 — 300).
- Оба seed дают прирост одного знака (+0.0012 и +0.0015), но порог +0.002 при CI > 0 не достигнут ни разу →
  **inconclusive**. Сравнение с item-stats частично смешано с seed baseline (42); честный ответ дала бы пара
  item-stats seed 7 — это H-018 (б).
- Срезы как у родителя: прирост в коротких лентах 5–20 (0.5740), длинные 101–300 без изменений (0.2711).
- Unbiased LambdaRank как одиночная модель — небольшой устойчивый плюс; основная ценность — как участник смеси.
  Дальше: смесь H-018 с обоими seed position-unbiased отдельным экспериментом.
