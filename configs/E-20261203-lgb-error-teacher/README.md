---
id: E-20261203-lgb-error-teacher
hypothesis: H-087     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-12-03
baseline: E-20261113-lgb-hist-v1
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-lgb-error-teacher

## Гипотеза

H-087. LightGBM даёт независимый порядок кандидатов для проверки разности рангов.

## Что меняется

LightGBM с табличными признаками `v1` учится только на лентах до 17.09 по Москве.
Берём 40 шардов из родительского конфига с отсечкой по времени. Делаем единственную
оценку на заранее заданном 800-м шаге. Источник события не входит в признаки. Модель поправки
учится по её предсказаниям на лентах 17–19.09. Для проверки разности рангов
нужны скоры всех кандидатов каждой используемой ленты.

## Критерий успеха

Артефакты закрывают всех кандидатов во внешнем по времени окне. Эффект оцениваем
по абляции разности рангов поверх поправки.

```bash
uv run python tools/train.py configs/E-20261203-lgb-error-teacher/config.py
```

Для третьего пункта потребуется предсказание всего окна 17–19.09. Экспорт этих
предсказаний относится к будущему раннеру поправки.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Черновик. Штатный LightGBM можно обучить с готовым кэшем признаков v1. Скоринг полного окна поправки требуется для запуска варианта с разностью рангов.
