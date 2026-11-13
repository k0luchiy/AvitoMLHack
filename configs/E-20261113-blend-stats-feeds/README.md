---
id: E-20261113-blend-stats-feeds
hypothesis: H-018     # from HYPOTHESES.md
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

# E-20261113-blend-stats-feeds

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Вариант (а): смесь двух готовых бустингов без ничьих — среднее z-скоров внутри ленты с равными весами.
Модели обучены на разных выборках train (item-stats: 170 шардов 17–19.09 по 40 негативов; more-feeds: больше
лент, меньше негативов на ленту), их ошибки частично независимы.

## Что меняется

Ничего не обучается: `blend.members = [E-20261113-lgb-item-stats, E-20261113-lgb-more-feeds]`, `weights=None`
(равные). Скоры участников z-нормируются внутри ленты и усредняются (`src/avito_rank/training/blend.py`).
Состав и веса зафиксированы до запуска и на val не подбираются.

## Критерий успеха

Принимаем, если Δ полного val NDCG к `E-20261113-lgb-item-stats` ≥ +0.0015 и нижняя граница 95% CI парного
бутстрепа > 0, **и** смесь не хуже лучшей одиночной модели состава (`more-feeds`, 0.3726) — это сравнение
записывается в «Выводы». Иначе inconclusive / rejected.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
