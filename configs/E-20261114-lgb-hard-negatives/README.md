---
id: E-20261114-lgb-hard-negatives
hypothesis: H-016     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-14
baseline: E-20261113-lgb-item-stats
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261114-lgb-hard-negatives

## Гипотеза

H-016 — Смесь похожих и случайных негативов при фиксированном бюджете строк (общее описание — в `HYPOTHESES.md`).
При фиксированном бюджете строк (те же 170 шардов 17–19.09, до 40 негативов на ленту) половина негативов
выбирается «трудными» — наиболее похожими на интересы пользователя, — а не случайно. Проверяем, дают ли
LambdaRank более информативные пары, не ломая перенос на val, где кандидаты перемешаны случайно.

## Что меняется

Только сэмплер train-негативов: `data.neg_hard_per_feed=20` (опция из `src/avito_rank/features/tabular.py`,
PR #38). Сложность — средний внутрилентовый percentile-rank `h_max` и `cos` (контекст на полной ленте);
20 трудных + случайные до 40. Число лент, признаки, модель, val/test — как у `E-20261113-lgb-item-stats`.
`pos` и скоры моделей в выборе не участвуют.

## Критерий успеха

Принять: Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.0015 и нижняя граница 95% CI парного
бутстрепа > 0; срез длинных лент (101–300) не хуже baseline. Отклонить: верхняя граница CI < 0.
Иначе — неоднозначно.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
