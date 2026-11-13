---
id: E-20261113-lgb-unique-history
hypothesis: H-013     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261113-lgb-unique-history — признаки по уникальным товарам истории

## Гипотеза

H-013 — История уникальных товаров вместо неявного перевзвешивания повторных действий (общее описание — в `HYPOTHESES.md`).

`HistorySimilarity` агрегирует по событиям, а не по товарам: ~30% событий истории — повторные вхождения
товара (30.4% на val), и один товар может занять несколько мест в top-5 и сдвинуть центроид. Даём модели
те же агрегаты по уникальным товарам, сохраняя повторы отдельным сигналом.

Диагностика до запуска (одиночный сигнал на val, ориентир): top-5 по уникальным товарам 0.3446 против
`h_top5` 0.3421.

## Что меняется

- Блок `history_unique` (8 колонок): `u_n`, `u_mean`, `u_top5`, `u_centroid`, `u_share08`, `u_share06`,
  `u_argmax_pos`, `u_argmax_reps`; кэш `v1-uniq` (`tools/build_features.py --version v1-uniq --blocks history_unique`),
  подклеен через `data.extra_feature_versions`. Определения зафиксированы в коде и PR #20 до запуска.
- Контекст ленты дополнительно для `u_top5` и `u_centroid` (+4 колонки). Итого +12 колонок.
- Остальное — как в `E-20261113-lgb-item-stats` (те же строки, порядок, seed; экономная загрузка даёт те же строки).
- H-014 (`E-20261113-lgb-src1-recent`) здесь не подключается: блоки проверяются по отдельности.

## Критерий успеха

По протоколу H-013…H-017: принять, если Δ val NDCG к `E-20261113-lgb-item-stats` ≥ +0.0015 и нижняя граница
95% CI > 0 (затем повтор со вторым seed для контроля и варианта); отклонить, если CI целиком ниже 0;
иначе — неоднозначно.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
