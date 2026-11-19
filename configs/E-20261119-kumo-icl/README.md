---
id: E-20261119-kumo-icl
hypothesis: H-039     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-19
baseline: E-20261114-lgb-covis
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261119-kumo-icl

## Гипотеза

H-039 — Kumo Relational (NVIDIA): in-context модель с контекстом из val как участник смеси (общее описание — в `HYPOTHESES.md`).
Этот эксперимент даёт скор модели — пункт (а) гипотезы; решение по гипотезе принимается в `E-20261119-blend-covis-kumo`.

## Что меняется

Модель `kumo_icl` (`src/avito_rank/models/kumo_icl.py`) вместо LightGBM, признаки `lgb-covis` (136 колонок), train не используется. CV по val: 5 фолдов по пользователям (`user_folds`, seed 0 — как в H-027); для отложенного фолда контекст — целые ленты остальных фолдов, все позитивы + до 20 случайных негативов, 10 000 строк на набор, 8 наборов (seed 0), скор — средний логит. fp16, `num_hops=0`. На test — первые 2 набора каждой из 5 моделей фолдов (контекст из всего val). Пакет `structured-data-models` 0.2.1, веса `nvidia/Kumo-Relational` v1.0.1.

## Критерий успеха

Самостоятельного критерия нет: модель заведомо слабее `lgb-covis` (замер-фильтр на фолде 0 — 0.3628 против 0.3727). Ожидание — около 0.365 OOF. Запуск считается успешным, если OOF посчитан на всём val без ничьих внутри лент; Δ к `lgb-covis` справочно. `decision` ставится по смеси.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
