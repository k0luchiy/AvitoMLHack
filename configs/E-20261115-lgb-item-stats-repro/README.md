---
id: E-20261115-lgb-item-stats-repro
hypothesis: H-003     # from HYPOTHESES.md
status: done
owner: Sisyphus
created: 2026-11-15
baseline: E-20261113-lgb-item-stats
decision: accepted
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37124        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261115-lgb-item-stats-repro

## Гипотеза

H-003 — Статистики объявлений по train (CTR, CTR с поправкой на позицию, частота показов, средняя позиция у прод-ранкера) (общее описание — в `HYPOTHESES.md`).
Что именно проверяет этот эксперимент.

## Что меняется

Отличия от `baseline` (конфиг, признаки, модель). Код меняется в `src/`, здесь только ссылки.

## Критерий успеха

Задаётся до запуска. Например: Δ val NDCG ≥ +0.002 и 95% CI парного бутстрепа не включает 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-15T06:30:55, commit `77a2964` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261115-lgb-item-stats-repro`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37124** |
| val NDCG@10 | 0.24524 |
| val NDCG@30 | 0.31362 |
| лучший шаг | 200 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 127 |
| время обучения, с | 1184 |

Срезы val NDCG:

- feed_size: 5-20: 0.5715 (2693), 21-50: 0.4084 (3286), 51-100: 0.3308 (3138), 101-300: 0.2705 (5306)
- history: 0: 0.3834 (194), 1-63: 0.3872 (1760), 64-255: 0.3739 (8293), 256: 0.3588 (4176)
<!-- results:end -->

## Выводы и решение

Локальное воспроизведение baseline `E-20261113-lgb-item-stats` на полном протоколе
170 шардов, `train_from=2026-09-17`, item-статистики до 15.09. Получено
val NDCG **0,37124** против 0,37152 у опубликованного запуска; разница в пределах
шума. Используется как baseline для H-015 и H-025, потому что локальный
`val_pred.parquet` нужен для парного бутстрепа.
