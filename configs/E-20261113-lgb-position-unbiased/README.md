---
id: E-20261113-lgb-position-unbiased
hypothesis: H-019     # from HYPOTHESES.md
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

# E-20261113-lgb-position-unbiased

## Гипотеза

H-019 — Позиционное смещение в функции потерь (unbiased LambdaRank), а не признаком (общее описание — в `HYPOTHESES.md`).
Вариант (а): смещение train по позиции показа учитывается в функции потерь — LightGBM оценивает
смещение каждой позиции внутри LambdaRank (`lgb.Dataset(position=...)`), а не через признак `pos`
(H-002 проиграла из-за константы на инференсе). Если сигнал train искажён порядком прод-ранкера,
скорректированные градиенты лучше переносятся на перемешанный val.

## Что меняется

Только `model.position_max=100`: позиция строки train (исходная `pos`, не номер после сэмплинга негативов)
обрезается до 100 — позиции ≥ 100 одна корзина (порог зафиксирован до запуска) — и передаётся в LightGBM.
`lambdarank_position_bias_regularization` — по умолчанию (0). Признаки, строки, сэмплинг, параметры — как у
`E-20261113-lgb-item-stats`. Код: `src/avito_rank/models/lgbm.py` (`position_max`), `training/runner.py`.

## Критерий успеха

Принимаем, если Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.002 и нижняя граница 95% CI парного
бутстрепа > 0. Δ > 0 с CI, включающим 0, — inconclusive (второй seed); Δ < 0 с CI ниже 0 — rejected.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
