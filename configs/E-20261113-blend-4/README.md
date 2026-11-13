---
id: E-20261113-blend-4
hypothesis: H-018     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: inconclusive     # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37450        # written by tools/train.py
delta: 0.00298           # written by tools/train.py (vs baseline)
delta_ci95: [0.0014, 0.00456] # written by tools/train.py
---

# E-20261113-blend-4

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Даёт ли второй seed unbiased LambdaRank (`E-20261113-lgb-position-unbiased-s2`) добавку к смеси трёх моделей
`E-20261113-blend-stats-feeds-posbias` (0.37422).

## Что меняется

Ничего не обучается: среднее z-скоров внутри ленты четырёх готовых запусков с равными весами (по 0.25) —
item-stats, more-feeds, position-unbiased (seed 42), position-unbiased-s2 (seed 7). Веса не подбираются; у
unbiased LambdaRank в сумме вес 0.5 — это следствие равных весов, а не выбор по val.

## Критерий успеха

Главное сравнение — с трёхмодельной смесью `E-20261113-blend-stats-feeds-posbias` (тем же бутстрепом, в «Выводах»):
принимаем, если Δ > 0 и нижняя граница 95% CI > 0; Δ > 0 с CI через 0 — inconclusive (выбираем смесь проще, три
модели); Δ < 0 — rejected. К item-stats (baseline конфига) — для таблицы.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-13T23:22:13, commit `dc3473c`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261113-blend-4`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37450** |
| val NDCG@10 | 0.24950 |
| val NDCG@30 | 0.31721 |
| участники смеси (веса) | `E-20261113-lgb-item-stats` (0.25), `E-20261113-lgb-more-feeds` (0.25), `E-20261113-lgb-position-unbiased` (0.25), `E-20261113-lgb-position-unbiased-s2` (0.25) |
| Δ к `E-20261113-lgb-item-stats` (95% CI) | +0.00298 [+0.00140, +0.00456] |

Срезы val NDCG:

- feed_size: 5-20: 0.5739 (2693), 21-50: 0.4136 (3286), 51-100: 0.3347 (3138), 101-300: 0.2727 (5306)
- history: 0: 0.3824 (194), 1-63: 0.3919 (1760), 64-255: 0.3766 (8293), 256: 0.3627 (4176)
<!-- results:end -->

## Выводы и решение

- Четыре участника: val NDCG **0.37450**, Δ к item-stats +0.00298 [+0.00140, +0.00456].
- К трёхмодельной смеси `E-20261113-blend-stats-feeds-posbias` (0.37422): **+0.00028** [−0.00045, +0.00102],
  p ≤ 0 = 0.235 → **inconclusive**: второй seed той же модели почти ничего не добавляет. Рабочей смесью остаётся
  трёхмодельная (проще, тот же результат в пределах шума).
- Вывод: разнообразие смеси дают разные схемы обучения (выборка train, функция потерь), а не seed. Следующие
  участники — модели другого класса (H-006) или другой выборки train (H-021).
