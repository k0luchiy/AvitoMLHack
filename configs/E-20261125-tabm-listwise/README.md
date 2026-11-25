---
id: E-20261125-tabm-listwise
hypothesis: H-064
status: draft
owner: k0luchiy
created: 2026-11-25
baseline: E-20261124-lgb-covis-full
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261125-tabm-listwise

## Гипотеза

H-064 — Listwise TabM + PLE. Гладкий MLP-ансамбль (BatchEnsemble, k=8 адаптеров) на тех же
139 табличных признаках, что у `lgb-covis-full`; PLE-кодирование числовых, эмбеддинг
категории, `listwise_softmax` по лентам. Цель — непохожее на деревья семейство для смеси.
Код — `nn/tabm.py`, `training/tabm.py`; ключ конфига `tabm`.

## Что меняется

Только модель: данные, окно 17–19.09, 40 негативов, контекст полной ленты, признаки и seed 42
совпадают с `E-20261124-lgb-covis-full`. `model` (LightGBM) из родителя не используется.
3 эпохи, отбор шага по официальной NDCG на полном val; `device="cuda"` (A100 `hiperf`),
на CPU-узле можно запустить с `--set tabm.device=cpu` для смоука.

## Критерий успеха (до запуска)

- одиночно val NDCG ≥ **0.375**;
- ранговая корреляция скоров с `E-20261124-lgb-covis-full` ≤ **0.95** (иначе семейство
  повторяет GBDT и для смеси не нужно);
- в смеси z-скоров с `E-20261124-blend-top3` Δ ≥ **+0.002** и нижняя граница 95% CI > 0
  (отдельный эксперимент `blend-tabm`).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
