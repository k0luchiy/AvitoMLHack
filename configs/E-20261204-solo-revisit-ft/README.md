---
id: E-20261204-solo-revisit-ft
hypothesis: H-088
status: draft
owner: k0luchiy
created: 2026-12-04
baseline: E-20261204-solo-revisit-ft-shuffle
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261204-solo-revisit-ft

## Гипотеза

H-088. Возврат к товару после других просмотров даёт дополнительную разметку
интереса и может улучшить ранжирование новых для пользователя объявлений.

## Что меняется

Стандартный файнтюн Solo на целевых действиях в лентах 17–19.09.2026.
Требуется `$AVITO_WORK_DIR/runs/E-20261204-solo-revisit-pre/model/model.pt`.
Входы, шаги, исходные данные и параметры быстрого файнтюна одинаковы с контролем.
[Файнтюн контроля](../E-20261204-solo-revisit-ft-shuffle/README.md)

## Критерий успеха

Сравниваем полный val и aged-val с контролем и обычным
`E-20261202-solo-ft-fast256`. Перед public заменяем только слот Solo
с весом 0.45 в `blend-all-diverse` и повторяем Stage2 на тех же фолдах.
Гейт требует +0.002 полного NDCG к Stage2, нижней границы 95% парного
интервала выше нуля и положительных дельт на aged-val и val с долями длин public.

## Результаты

<!-- results:start -->
_Заполняется автоматически после запуска._
<!-- results:end -->
