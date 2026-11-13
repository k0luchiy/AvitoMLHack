---
id: E-20261113-lgb-src1-recent
hypothesis: H-014     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261113-lgb-src1-recent — краткосрочный интерес внутри источника 1

## Гипотеза

H-014 — Краткосрочный интерес внутри сильного источника истории (общее описание — в `HYPOTHESES.md`).

`h_max_s1` — третий по gain признак `E-20261113-lgb-item-stats`, но это максимум за всю историю. Окна
`h_max8`/`h_max32`/`h_centroid16` и вес `0.95**index` считаются по общей истории, где источники перемешаны.
Даём модели близость кандидата к *последним* событиям источника 1 и признаки активности источника.

Диагностика до запуска (одиночные сигналы на val, только ориентир): `s1_max16` 0.3453, `s1_max4` 0.3438,
`s1_cent16` 0.3396 против `h_max_s1` 0.3424 и `h_max` 0.3434.

## Что меняется

- Блок `history_source_recent` (8 колонок): `s1_max4/mean4/max16/mean16`, `s1_cent16`, `s1_cnt16/cnt64`,
  `s1_last_pos`; кэш `v1-src1` (`tools/build_features.py --version v1-src1 --blocks history_source_recent`),
  подклеен через `data.extra_feature_versions`. Окна 4/16 и префиксы 16/64 зафиксированы в H-014, не подбирались.
- Контекст ленты (ранг, отклонение от среднего) дополнительно для `s1_max16` и `s1_cent16` (+4 колонки) —
  как у остальных близостей к истории. Итого +12 колонок.
- Остальное — как в `E-20261113-lgb-item-stats` (те же строки, порядок, seed). Train грузится экономной загрузкой
  (`load_table(..., lean=True)`), которая даёт те же строки и порядок, что и у baseline.

## Критерий успеха

По протоколу H-013…H-017: принять, если Δ val NDCG к `E-20261113-lgb-item-stats` ≥ +0.0015 и нижняя граница
95% CI > 0 (затем повтор со вторым seed для контроля и варианта); отклонить, если CI целиком ниже 0;
иначе — неоднозначно. Источники 0/2 и условие по категории — только последующими абляциями.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
