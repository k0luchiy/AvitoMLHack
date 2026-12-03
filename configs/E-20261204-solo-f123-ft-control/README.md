---
id: E-20261204-solo-f123-ft-control
hypothesis: H-090
status: draft
owner: k0luchiy
created: 2026-12-04
baseline: ""
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261204-solo-f123-ft-control

## Восстановление персональных признаков при предобучении Solo

Контрольный файнтюн наследует тот же fast256, что и опыт. Он использует
настоящие `f1–f3`, обычный ранкер и окно с 17.09.2026 00:00 МСК до конца train.
Единственное отличие от опытного файнтюна связано с источником начальных весов.
Раннер читает `model/model.pt` из запуска `E-20261204-solo-f123-pre-control`.

Контроль задаёт базу для парного сравнения полных val. Условия перехода
к ансамблю и public описаны в опыте `E-20261204-solo-f123-ft`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->
