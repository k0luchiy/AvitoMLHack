---
id: H-YYYYMMDD-slug
title: Краткое название гипотезы
status: proposed          # proposed | running | supported | refuted | inconclusive | archived
owner: nickname
created: YYYY-MM-DD
updated: YYYY-MM-DD
tags: []                  # например: [features, history, catboost]
experiments: []           # список E-ID
success_criteria:
  val_ndcg_delta: ">= +0.005 vs B0"
  public_ndcg_delta: ">= +0.003"
---

# H-...: Краткое название

## Motivation

Почему это может сработать. Какие наблюдения/статьи/результаты это мотивируют.

## Assumption

Что именно проверяем. Формулировка должна быть проверяемой.

## Method

- данные: train/val, версия;
- модель: CatBoost / LightGBM / NN;
- фичи: список;
- валидация: полный val + time-holdout;
- метрика: NDCG, NDCG@30;
- что считаем успехом.

## Risks

- утечки;
- стоимость обучения;
- ограничения данных;
- риск переобучения на public.

## Results

Заполняется после экспериментов. Кратко: что получилось, какие E-ID, какие метрики.

## Decision

Принято / отклонено / нужно ещё. Почему. Что делать дальше.
