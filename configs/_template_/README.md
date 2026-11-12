---
id: {{id}}
hypothesis: {{hypothesis}}     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: {{owner}}
created: {{date}}
baseline: {{base}}
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# {{id}}

## Гипотеза

{{hypothesis}} — {{hypothesis_title}} (общее описание — в `HYPOTHESES.md`).
Что именно проверяет этот эксперимент.

## Что меняется

Отличия от `baseline` (конфиг, признаки, модель). Код меняется в `src/`, здесь только ссылки.

## Критерий успеха

Задаётся до запуска. Например: Δ val NDCG ≥ +0.002 и 95% CI парного бутстрепа не включает 0.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
