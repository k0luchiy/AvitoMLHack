---
id: E-20261201-solo-ft-2win
hypothesis: H-080
status: draft
owner: k0luchiy
created: 2026-12-01
baseline: E-20261130-solo-finetune-v2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261201-solo-ft-2win

## Гипотеза

H-080 — Двухоконный finetune `Solo`: `13–16.09` + `17–19.09`.

## Почему и что меняется

Тот же `solo-pretrain`, архитектура, `lr=3e-4`, `backbone_lr_mult=0.2`, seed 42 и бюджет 200k, что у `solo-finetune-v2`, но коллаборативная ветка видит ещё окно `13–16.09` со своими `item_stats` (до 09-11) и `cf1_w1` (пары до 09-11). Чистая абляция эффекта данных.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.39196** (Δ ≥ +0.00100 к `solo-finetune-v2`) с нижней границей 95% CI > 0;
- рост NDCG и `recall@30` на `feed_size=101–300` выше `0.2857 / 0.428`;
- нет просадки на `history=0` (≥ 0.3545).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
