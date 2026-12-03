---
id: E-20261203-solo-error-recency
hypothesis: H-087     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-12-03
baseline: E-20261130-stage2-all-diverse
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-solo-error-recency

## Гипотеза

H-087. Положение похожих событий в истории помогает понять, какие пропущенные товары стоит поднимать.

## Что меняется

Пары, бюджет и параметры модели совпадают с контрольным плечом.
Поправка дополнительно получает позицию каждого выбранного события в хронологическом
порядке истории. Индекс 0 соответствует самому недавнему событию. Свежесть измеряется
порядковым номером. Источник события отдельно в поправку не передаётся.

## Критерий успеха

Сравниваем с сохранёнными OOF-скорами `stage2-all-diverse` на полном val.
Для продолжения нужен прирост NDCG не менее **+0.002**, нижняя граница парного 95% CI
по пользователям выше нуля, положительная дельта на aged-val и рост recall@30
на лентах с 101–300 кандидатами. NDCG с долями длин как на паблике публикуем рядом
с основной метрикой. При сравнении с плечом без давности используем один и тот же
набор лент и одинаковые настройки.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Черновик. Для запуска нужны общий скоринг Solo и раннер поправки.
