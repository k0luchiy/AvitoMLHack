---
id: E-20261204-solo-revisit-ft-shuffle
hypothesis: H-088
status: draft
owner: k0luchiy
created: 2026-12-04
baseline: E-20261202-solo-ft-fast256
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261204-solo-revisit-ft-shuffle

## Гипотеза

H-088. Возврат к товару после других просмотров даёт дополнительную разметку
интереса и может улучшить ранжирование новых для пользователя объявлений.

## Что меняется

Стандартный файнтюн Solo на целевых действиях в лентах 17–19.09.2026.
Требуется `$AVITO_WORK_DIR/runs/E-20261204-solo-revisit-pre-shuffle/model/model.pt`.
От основного файнтюна отличается только инициализацией из предобучения на
перемешанных метках. [Основной файнтюн](../E-20261204-solo-revisit-ft/README.md)

## Критерий успеха

Сравниваем с основным файнтюном на полном val и aged-val. Отдельно
сохраняем разницу относительно обычного `E-20261202-solo-ft-fast256`.

## Результаты

<!-- results:start -->
_Заполняется автоматически после запуска._
<!-- results:end -->
