---
id: E-20261113-blend-stats-feeds-posbias
hypothesis: H-018     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: accepted       # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37422        # written by tools/train.py
delta: 0.00269           # written by tools/train.py (vs baseline)
delta_ci95: [0.0012, 0.00416] # written by tools/train.py
---

# E-20261113-blend-stats-feeds-posbias

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Добавление в смесь модели с другими градиентами: unbiased LambdaRank (`E-20261113-lgb-position-unbiased`,
H-019, inconclusive одиночно, +0.0012) к паре item-stats + more-feeds (`E-20261113-blend-stats-feeds`, 0.3730).

## Что меняется

Ничего не обучается: среднее z-скоров внутри ленты трёх готовых запусков с равными весами — item-stats,
more-feeds, position-unbiased. Состав выбран до запуска по принципу «все одиночные модели серии с Δ ≥ 0 к item-stats
на тех же признаках v1»; результат H-020 в выборе не участвовал.

## Критерий успеха

Принимаем, если Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.0015 с нижней границей 95% CI > 0
**и** смесь не хуже пары `E-20261113-blend-stats-feeds` (0.3730) — сравнение с парой считается тем же бутстрепом
и записывается в «Выводы». Если добавка третьего участника не даёт Δ > 0 к паре — inconclusive.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-13T23:00:19, commit `1951cb8`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261113-blend-stats-feeds-posbias`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37422** |
| val NDCG@10 | 0.24890 |
| val NDCG@30 | 0.31662 |
| участники смеси (веса) | `E-20261113-lgb-item-stats` (0.333333), `E-20261113-lgb-more-feeds` (0.333333), `E-20261113-lgb-position-unbiased` (0.333333) |
| Δ к `E-20261113-lgb-item-stats` (95% CI) | +0.00269 [+0.00120, +0.00416] |

Срезы val NDCG:

- feed_size: 5-20: 0.5722 (2693), 21-50: 0.4136 (3286), 51-100: 0.3341 (3138), 101-300: 0.2731 (5306)
- history: 0: 0.3839 (194), 1-63: 0.3918 (1760), 64-255: 0.3762 (8293), 256: 0.3623 (4176)
<!-- results:end -->

## Выводы и решение

- Смесь z-скоров item-stats + more-feeds + position-unbiased: val NDCG **0.37422**, Δ к item-stats **+0.00269**
  [+0.00120, +0.00416] — критерий выполнен.
- К паре `E-20261113-blend-stats-feeds` (0.3730): **+0.00119** [+0.00034, +0.00212], p ≤ 0 = 0.006; к лучшему
  одиночному участнику `more-feeds` (0.3726): +0.00159 [+0.00018, +0.00287] (тот же бутстреп по `val_pred.parquet`).
- Модель unbiased LambdaRank одиночно незначима (+0.0012), но в смеси даёт значимую добавку: её ошибки менее
  коррелированы с остальными.
- Срезы: прирост во всех размерах лент; история 0 (194 ленты) — 0.3839 против 0.3862 у item-stats.
- **Решение: accepted** — текущий лучший результат на val. Сабмит: `tools/predict.py` для трёх участников, затем для
  этого конфига (решают люди). Дальше: добавлять участников с другими градиентами/выборками (seed, H-006).
