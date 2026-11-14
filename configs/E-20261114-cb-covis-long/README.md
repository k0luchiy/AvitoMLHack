---
id: E-20261114-cb-covis-long
hypothesis: H-008     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261114-cb-covis
decision: rejected       # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37787        # written by tools/train.py
delta: 0.00000           # written by tools/train.py (vs baseline)
delta_ci95: [0.0, 0.0]   # written by tools/train.py
---

# E-20261114-cb-covis-long

## Гипотеза

H-008 — Смешивание бустингов разных семейств (CatBoost YetiRank на тех же признаках) (общее описание — в `HYPOTHESES.md`).
Недообучен ли CatBoost YetiRank с `cf1`: у `E-20261114-cb-covis` лучший шаг 1400 из 1500, val ещё рос.

## Что меняется

Только `model.num_boost_round`: 3000 вместо 1500 (lr 0.1, depth 8 — как были). Раннер оценивает усечённые модели каждые 100 деревьев и берёт лучшую по val, как у всех экспериментов.

## Критерий успеха

Δ к `E-20261114-cb-covis` с нижней границей 95% CI > 0 — accepted, модель заменяет `cb-covis` в смеси (новая смесь — отдельный эксперимент). CI включает 0 — inconclusive; лучший шаг ≤ 1500 — 1500 деревьев хватало.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-14T23:15:51, commit `f025df1`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261114-cb-covis-long`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37787** |
| val NDCG@10 | 0.25271 |
| val NDCG@30 | 0.32132 |
| лучший шаг | 1400 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 136 |
| время обучения, с | 5802 |
| Δ к `E-20261114-cb-covis` (95% CI) | +0.00000 [+0.00000, +0.00000] |

Срезы val NDCG:

- feed_size: 5-20: 0.5775 (2693), 21-50: 0.4183 (3286), 51-100: 0.3364 (3138), 101-300: 0.2761 (5306)
- history: 0: 0.3747 (194), 1-63: 0.3927 (1760), 64-255: 0.3801 (8293), 256: 0.3673 (4176)
<!-- results:end -->

## Выводы и решение

**Отклонено:** CatBoost с `cf1` не недообучен. Первые 1500 деревьев совпали с `E-20261114-cb-covis` до последнего знака
(тот же seed и параметры), дальше val падает: 1500 — 0.3776, 1600 — 0.3772, 1700 — 0.3772, 1800 — 0.3773,
ранняя остановка на 1800. Лучший шаг тот же — 1400, модель та же, Δ = 0.

Уже от 900 до 1500 деревьев val колебался в пределах ±0.0004 при CI сравнений ±0.002 — это было плато, а «лучший шаг
1400 из 1500» не означал недообучения. 1500 деревьев (lr 0.1) хватает; дольше CatBoost не обучать, смесь
`E-20261114-blend-covis` не меняется. Обучение ~1 ч 36 мин.
