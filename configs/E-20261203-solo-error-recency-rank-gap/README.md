---
id: E-20261203-solo-error-recency-rank-gap
hypothesis: H-087     # from HYPOTHESES.md
status: abandoned        # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-12-03
baseline: E-20261203-solo-error-recency
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-solo-error-recency-rank-gap

## Гипотеза

H-087. Несогласие Solo и независимого бустинга помогает поправке находить пропущенные цели.

## Что меняется

Добавляем один признак в поправку из прошедшего гейт плеча пункта 1.
Разность нормированных внутриленточных рангов Solo и LightGBM положительна, когда
LightGBM ставит кандидата выше Solo. Оба ранкера обучаются до окна 17–19.09 и
замораживаются перед его скорингом. Состав пар задаёт Solo. Настройки и остальные признаки
берём из родительского конфига.

## Критерий успеха

Сравниваем с родительской поправкой на полном val. Ожидаем положительную дельту
с нижней границей парного 95% CI выше нуля. Кандидат также должен сохранять выигрыш
к Stage2 на aged-val и рост recall@30 на длинных лентах.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Не запускался: гейт H-087 не пройден — `solo-error-recency` дал Δ ≈ 0 (aged и recall@30 отрицательны), поэтому абляция разности рангов с `E-20261203-lgb-error-teacher` не имеет смысла. Конфиг оставлен как заготовка на случай возврата к направлению.
