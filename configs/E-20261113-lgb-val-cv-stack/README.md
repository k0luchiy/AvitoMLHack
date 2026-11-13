---
id: E-20261113-lgb-val-cv-stack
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

# E-20261113-lgb-val-cv-stack — стекинг: скор модели на train + доучивание на val (CV)

## Гипотеза

H-005 — Обучение и на val (кросс-валидация по лентам val, оценка out-of-fold) (общее описание — в `HYPOTHESES.md`).

`E-20261113-lgb-val-cv` показал: одного val мало, чтобы учить ранжирование с нуля (OOF 0.3623 против 0.3678),
модель переобучается на сотне деревьев. Но val несёт то, чего нет в train, — метки без позиционного смещения.
Здесь модель на val не учится с нуля, а поправляет скор модели на train: скор `E-20261113-lgb-hist-v1`
и его ранг в ленте — признаки, остальные признаки те же. Если смещение train искажает отдельные признаки
(популярность, категория), поправка на честных метках должна это частично исправить.

## Что меняется

- Как в `E-20261113-lgb-val-cv`: 5-fold CV по пользователям val, OOF-оценка, один лучший шаг на все фолды.
- `data.stack_from=["E-20261113-lgb-hist-v1"]`: признак `stack__E-20261113-lgb-hist-v1` (val — её предсказания на val,
  на котором она не обучалась; test — `test_pred.parquet`) + его ранг и отклонение в ленте.
- Модель меньше и медленнее: `num_leaves=15`, `min_data_in_leaf=200`, `learning_rate=0.03`, до 1500 деревьев,
  оценка каждые 25.
- Baseline для бутстрепа — `E-20261113-lgb-hist-v1` (сравнение с ним и есть вопрос: даёт ли val прирост сверху).

Оговорка: лучший шаг `hist-v1` выбирался по val, так что его скор на val чуть оптимистичен (один скаляр);
та же оговорка относится к самому `hist-v1`, поэтому сравнение честное.

## Критерий успеха

Δ OOF val NDCG к `E-20261113-lgb-hist-v1` ≥ +0.002 и 95% CI парного бутстрепа не включает 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
