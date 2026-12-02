---
id: E-20261202-solo-ft-fast256
hypothesis: H-083
status: draft
owner: k0luchiy
created: 2026-12-02
baseline: E-20261130-solo-finetune-v2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261202-solo-ft-fast256

## Гипотеза

H-083 — Калибровочный бейзлайн быстрого режима для Solo finetune (`B=256`, `ema=0.9980`, `lr=6e-4`).

## Что меняется

Проверяет, что новый 4×-режим (`per-feed attention_budget` + `B=256` + `buffer_feeds=1024` + масштабированный `ema=0.9980` = `0.9995⁴`) воспроизводит качество `solo-finetune-v2` (0.39096) / `solo-ft-cos60k` (0.39073) на тех же 3.84M лент (`15k × 256`) за ~2.5–3.5 ч вместо 9–15 ч.

## Критерий успеха (до запуска)

- val NDCG ≥ **0.39050** (|Δ| ≤ 0.0005 к `0.39096`, CI включает 0 или > 0);
- время обучения ≤ **4.5 ч** на A100 (≥ 2× быстрее `solo-ft-cos60k`);
- нет просадки на `101–300` (≥ 0.2852) и `n_pos=1` (≥ 0.3860).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после завершения.
