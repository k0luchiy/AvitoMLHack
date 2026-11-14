---
id: E-20261114-lgb-covis-s2
hypothesis: H-018     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261114-lgb-covis
decision: inconclusive   # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37671        # written by tools/train.py
delta: -0.00040          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00255, 0.00175] # written by tools/train.py
---

# E-20261114-lgb-covis-s2

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Проверяем, даёт ли усреднение по seed прирост поверх модели с `cf1` (как `E-20261113-lgb-item-stats-s2` для item-stats).

## Что меняется

Только seed LightGBM: 7 вместо 1 (бэггинг и выбор признаков). Признаки, строки, параметры — как у `E-20261114-lgb-covis`.

## Критерий успеха

Это участник смеси `E-20261114-blend-covis`. Отдельно: Δ к `E-20261114-lgb-covis` с CI > 0 — accepted; CI включает 0 — inconclusive (решение по нему принимается в смеси); CI < 0 — rejected, в смесь не идёт.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-14T20:31:20, commit `01bee38`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261114-lgb-covis-s2`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37671** |
| val NDCG@10 | 0.25105 |
| val NDCG@30 | 0.32016 |
| лучший шаг | 500 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 136 |
| время обучения, с | 496 |
| Δ к `E-20261114-lgb-covis` (95% CI) | -0.00040 [-0.00255, +0.00175] |

Срезы val NDCG:

- feed_size: 5-20: 0.5743 (2693), 21-50: 0.4193 (3286), 51-100: 0.3355 (3138), 101-300: 0.2744 (5306)
- history: 0: 0.3526 (194), 1-63: 0.3898 (1760), 64-255: 0.3802 (8293), 256: 0.3654 (4176)
<!-- results:end -->

## Выводы и решение

**Inconclusive** (по критерию: CI включает 0). val 0.3767, Δ к `E-20261114-lgb-covis` −0.0004 [−0.0026, +0.0018] —
та же модель с другим seed, разброс по seed ~0.0005. Лучший шаг 500 (у seed 1 — 600).

Как участник смеси полезен: разведка на val (не решение) — `lgb-covis` + `lgb-covis-s2` = 0.3781,
вместе с `lgb-covis-unbiased` = 0.3786 против 0.3771 у одной модели. Решение — в `E-20261114-blend-covis`
(ждёт `E-20261114-cb-covis`). Тестовые предсказания сохранены (`test_pred.parquet`).
