---
id: E-20261113-lgb-val-cv
hypothesis: H-005     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-hist-v1
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261113-lgb-val-cv — LightGBM только на val (5-fold CV по пользователям)

## Гипотеза

H-005 — Обучение и на val (кросс-валидация по лентам val, оценка out-of-fold) (общее описание — в `HYPOTHESES.md`).

Val собран как test: кандидаты показаны в случайном порядке, метки без позиционного смещения. Train показан в
порядке прод-ранкера: CTR падает с позицией от 7.8% до 1%, а признаки, связанные со скором прод-ранкера,
выучиваются с искажением (на строках train «мало показов — лучше», на val наоборот, см. `docs/architecture.md`).
Проверяем, сравнима ли модель, обученная только на 14 тыс. честных лент val (out-of-fold), с моделью на
245 тыс. смещённых лент train. Это первая точка для H-005; дальше — train + val и стекинг.

## Что меняется

- Обучение на val: `cv = dict(folds=5, seed=0, with_train=False)` (`src/avito_rank/training/cv.py`).
  Пользователи val делятся на 5 фолдов; модель фолда учится на ~80% лент, предсказывает остальные; лучший
  шаг выбирается один по OOF NDCG на полном val (как и у baseline — по val).
- Модель меньше: `num_leaves=31` (было 63), `min_data_in_leaf=100` (было 200), `eval_every=50`.
- Признаки — как в `E-20261113-lgb-hist-v1` (v1 + контекст ленты); train не используется.
- Сабмит — среднее 5 моделей фолдов.

## Критерий успеха

- Подтверждает H-005: OOF val NDCG выше `E-20261113-lgb-hist-v1` и 95% CI не включает 0.
- Неоднозначно: CI включает 0 — val-модель сопоставима при в 17 раз меньших данных; тогда проверяем
  train + val и стекинг (эксперименты по H-005 ниже по списку).
- Отклонить: CI целиком ниже 0.

Оговорка: OOF-оценка честная по лентам, но гиперпараметры подбирались на том же val — как у всех
экспериментов; переход на public оценить по сабмиту (решают люди).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
