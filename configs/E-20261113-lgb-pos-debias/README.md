---
id: E-20261113-lgb-pos-debias
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-hist-v1
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
---

# E-20261113-lgb-pos-debias — дебайасинг позиции признаком

## Гипотеза

Метки train — это «релевантность × вероятность, что объявление увидели». Вторая часть зависит от позиции,
которую задал прод-ранкер: на позициях 0–9 позитивов 6%, ниже около 1%. В val/test порядок случайный,
и позиция на метку не влияет. Без `pos` модель вынуждена объяснять позиционный эффект через признаки,
связанные с порядком прод-ранкера, и переносит это смещение в val. Если дать `pos` признаком в train
и подставить одну константу на val/test, позиционный эффект уйдёт в `pos`, а ранжирование будет по
релевантности.

## Что меняется

- `data.pos_feature=True`: в train настоящий `pos`; на val/test у всех кандидатов `pos = 0`
  (`data.pos_inference_value`), настоящий `pos` там не читается (его нет).
- Остальное как в `E-20261113-lgb-hist-v1` (признаки v1, 40 шардов, до 40 негативов на ленту, тот же LightGBM).

## Критерий успеха

Δ val NDCG к `E-20261113-lgb-hist-v1` ≥ +0.002 и 95% CI парного бутстрепа по лентам не включает 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

—
