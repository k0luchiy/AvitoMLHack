---
id: E-20261124-stage2-full
hypothesis: H-027
status: draft
owner: k0luchiy
created: 2026-11-24
baseline: E-20261124-blend-with-nn
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261124-stage2-full

## Гипотеза

H-027 — вторая ступень на метках val: small LightGBM поверх score'ов смеси, OOF по 5 фолдам пользователей. На 40 шардах дала 0.37172 против 0.37055 base.

## Что меняется

Конфиг `E-20261116-cv-stage2-blend40` с `init_from=E-20261124-blend-with-nn`, `data.train_files=0`, 5 фолдов, 100 раундов, lr 0.02. Метки val используются только cross-fitted; в train не попадают.

## Критерий успеха (до запуска)

- val NDCG > `blend-with-nn` с 95% CI > 0;
- улучшение сохраняется на `n_pos=1` и крупных лентах.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
