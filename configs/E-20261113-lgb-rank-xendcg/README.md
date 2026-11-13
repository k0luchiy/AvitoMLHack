---
id: E-20261113-lgb-rank-xendcg
hypothesis: H-017     # from HYPOTHESES.md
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

# E-20261113-lgb-rank-xendcg — RankXENDCG вместо LambdaRank

## Гипотеза

H-017 — RankXENDCG вместо LambdaRank на тех же признаках и строках (общее описание — в `HYPOTHESES.md`).

Все модели на train учатся с `objective=lambdarank` и `lambdarank_truncation_level=30`. RankXENDCG — другая
listwise-функция потерь (кросс-энтропия к распределению меток со случайными «гаммами» на итерации), она иначе
распределяет градиент между несколькими позитивами и сэмплированными негативами ленты. Проверяем, даёт ли
одна смена функции потерь прирост на тех же признаках и строках.

## Что меняется

- `model.params.objective="rank_xendcg"` (было `lambdarank`). Больше ничего: данные (train 17–19.09, 170 шардов,
  до 40 негативов), признаки (v1 + контекст + item-статистики), остальные параметры и seed — как в
  `E-20261113-lgb-item-stats`. `lambdarank_truncation_level` к новой цели не относится.
- Отбор итерации — по точной полной NDCG на val, как обычно.

## Критерий успеха

По протоколу H-013…H-017 (`HYPOTHESES.md`):
- принять: Δ val NDCG к `E-20261113-lgb-item-stats` ≥ +0.001 и нижняя граница 95% CI парного бутстрепа > 0;
  после этого — повтор с другим заранее выбранным seed (`seed=2` в параметрах модели) для контроля и варианта;
- отклонить: CI целиком ниже 0;
- иначе — неоднозначно. Смесь с LambdaRank здесь не проверяется (отдельный эксперимент с заранее фиксированными весами).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
