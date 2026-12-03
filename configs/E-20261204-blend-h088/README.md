---
id: E-20261204-blend-h088
hypothesis: H-088
status: draft
owner: k0luchiy
created: 2026-12-04
baseline: E-20261130-blend-all-diverse
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261204-blend-h088

## Что меняется

В бленде заменяем слот `solo-finetune-v2` на `E-20261204-solo-revisit-ft`.
Вес слота 0.45. Для запуска нужны полные val-предсказания всех участников.

## Критерий успеха

Полный val выше базового бленда. Решение о public принимаем по
`E-20261204-stage2-h088`, который использует этот бленд.

## Результаты

<!-- results:start -->
<!-- results:end -->
