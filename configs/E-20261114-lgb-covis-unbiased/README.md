---
id: E-20261114-lgb-covis-unbiased
hypothesis: H-019     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261114-lgb-covis
decision: inconclusive   # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37729        # written by tools/train.py
delta: 0.00018           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00175, 0.00214] # written by tools/train.py
---

# E-20261114-lgb-covis-unbiased

## Гипотеза

H-019 — Позиционное смещение в функции потерь (unbiased LambdaRank), а не признаком (общее описание — в `HYPOTHESES.md`).
Позиционная поправка в функции потерь (H-019) на признаках с `cf1`: модель другого вида ошибок для смеси.

## Что меняется

`model.position_max=100` (unbiased LambdaRank по `pos` train, как `E-20261113-lgb-position-unbiased`); `pos` не признак и на val/test не читается. Остальное — как у `E-20261114-lgb-covis`.

## Критерий успеха

Это участник смеси `E-20261114-blend-covis`. Отдельно: Δ к `E-20261114-lgb-covis` с CI > 0 — accepted; CI включает 0 — inconclusive (решение по нему принимается в смеси); CI < 0 — rejected, в смесь не идёт.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-14T20:40:43, commit `4ac0dcc`, артефакты: `/home/gintoki/projects/avito/work/runs/E-20261114-lgb-covis-unbiased`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37729** |
| val NDCG@10 | 0.25187 |
| val NDCG@30 | 0.32042 |
| лучший шаг | 400 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 136 |
| время обучения, с | 462 |
| Δ к `E-20261114-lgb-covis` (95% CI) | +0.00018 [-0.00175, +0.00214] |

Срезы val NDCG:

- feed_size: 5-20: 0.5772 (2693), 21-50: 0.4179 (3286), 51-100: 0.3366 (3138), 101-300: 0.2747 (5306)
- history: 0: 0.3791 (194), 1-63: 0.3931 (1760), 64-255: 0.3799 (8293), 256: 0.3654 (4176)
<!-- results:end -->

## Выводы и решение

**Inconclusive** (по критерию: CI включает 0). val 0.3773, Δ к `E-20261114-lgb-covis` +0.0002 [−0.0018, +0.0021] —
как и в H-019 на item-stats (+0.0012, CI через 0), позиционная поправка в лоссе на val не даёт значимого прироста.
Лучшая одиночная модель на сегодня. Лучший шаг 400.

Как участник смеси — самый полезный: разведка на val (не решение) — `lgb-covis` + `lgb-covis-unbiased` = 0.3784,
все три LightGBM с `cf1` = 0.3786. Решение — в `E-20261114-blend-covis` (ждёт `E-20261114-cb-covis`).
Тестовые предсказания сохранены (`test_pred.parquet`).
