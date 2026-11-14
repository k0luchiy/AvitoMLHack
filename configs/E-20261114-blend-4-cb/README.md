---
id: E-20261114-blend-4-cb
hypothesis: H-008     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-blend-stats-feeds-posbias
decision: inconclusive         # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37399        # written by tools/train.py
delta: -0.00023          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00106, 0.00062] # written by tools/train.py
---

# E-20261114-blend-4-cb

## Гипотеза

H-008 — Смешивание бустингов разных семейств (CatBoost YetiRank на тех же признаках) (общее описание — в `HYPOTHESES.md`).
Основная проверка H-008: даёт ли второе семейство бустинга (CatBoost YetiRank) прирост в смеси с принятой
трёхмодельной смесью LightGBM, потому что ошибается иначе, чем LightGBM на тех же признаках.

## Что меняется

Состав смеси: три участника `E-20261113-blend-stats-feeds-posbias` + `E-20261114-cb-yetirank`, равные веса 0.25
(среднее внутрилентовых z-скоров, `training/blend.py`). Веса по val не подбираются. Состав зафиксирован
до окончания обучения CatBoost.

## Критерий успеха

Принять: Δ полного val NDCG к `E-20261113-blend-stats-feeds-posbias` ≥ +0.001 и нижняя граница 95% CI
парного бутстрепа > 0. Отклонить: верхняя граница CI < 0. Иначе — неоднозначно.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-14T15:12:24, commit `4c02313`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261114-blend-4-cb`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37399** |
| val NDCG@10 | 0.24829 |
| val NDCG@30 | 0.31662 |
| участники смеси (веса) | `E-20261113-lgb-item-stats` (0.25), `E-20261113-lgb-more-feeds` (0.25), `E-20261113-lgb-position-unbiased` (0.25), `E-20261114-cb-yetirank` (0.25) |
| Δ к `E-20261113-blend-stats-feeds-posbias` (95% CI) | -0.00023 [-0.00106, +0.00062] |

Срезы val NDCG:

- feed_size: 5-20: 0.5726 (2693), 21-50: 0.4131 (3286), 51-100: 0.3337 (3138), 101-300: 0.2728 (5306)
- history: 0: 0.3840 (194), 1-63: 0.3919 (1760), 64-255: 0.3757 (8293), 256: 0.3626 (4176)
<!-- results:end -->

## Выводы и решение

**Неоднозначно (без прироста).** Четыре модели с равными весами: val NDCG **0.37399**, к трёхмодельной смеси
`E-20261113-blend-stats-feeds-posbias` −0.00023 [−0.00106, +0.00062] — порог +0.001 не достигнут, CI вокруг нуля.

- Причина — нет разнообразия: ранговая корреляция CatBoost с участниками 0.972–0.975, на уровне их корреляций
  между собой. Четвёртый почти одинаковый участник лишь перераспределяет вес.
- Рабочей остаётся `E-20261113-blend-stats-feeds-posbias`. Дальше по смесям — только участники на другом входе
  (сеть с item-статистиками, H-006) или на других данных (H-021, все дни train), а не другое семейство
  бустинга на тех же признаках.
