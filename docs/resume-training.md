# Чекпоинты и продолжение обучения

Механизм общий для **всех нейросетевых архитектур** (`nn.arch`): `decoder`, `mono_neuromorphic`,
`feed_graph`, `decoupled`, `solo_transformer`. Он живёт в `src/avito_rank/training/nn.py`,
поэтому не зависит от конкретной модели.

## Периодический чекпоинт

```python
nn = dict(
    save_every=10000,   # по умолчанию 10000 шагов; 0 — только финальный чекпоинт
)
```

Каждые `save_every` шагов пишется:

- `$AVITO_WORK_DIR/runs/<id>/checkpoint.pt` — полное состояние: model, EMA, optimizer, step,
  `feeds_seen`/`rows_seen`, `runner.best`, `best_state`, `best_pred`, `model_params`;
- `$AVITO_WORK_DIR/runs/<id>/model/` — лучшая по val модель (`model.pt` + `model.json`).

Финальный `checkpoint.pt` пишется всегда, даже если `save_every=0`.

## Продолжение после краша

Новый конфиг наследует старый и указывает `resume_from`:

```python
_base_ = ["../E-20261129-solo-pretrain/config.py"]

experiment = dict(
    id="E-20261129-solo-pretrain-resume",
    baseline="E-20261129-solo-pretrain",
)

nn = dict(
    resume_from="E-20261129-solo-pretrain",  # id или путь к checkpoint.pt
)
```

`train_nn` восстановит model/EMA/optimizer, `step` и лучшие метрики; цикл начнётся со
следующего шага. DataLoader начинает поток шардов заново (порядок данных не
воспроизводится побитово), но forward/backward уже пройденных шагов не повторяются.

## Дообучение на больший бюджет

Чтобы проверить 100k-модель на 200k шагах, не прогоняя первые 100k:

```python
_base_ = ["../E-...-100k/config.py"]

experiment = dict(id="E-...-100k-to-200k", baseline="E-...-100k")

nn = dict(
    resume_from="E-...-100k",
    max_steps=200000,
    save_every=10000,
)
```

`step` продолжается с 100k, а cosine-LR пересчитывается под новый `max_steps` (100k/200k),
то есть обучение идёт по новой кривой с текущей точки, а не с шага 0.

## Ограничения

- `nn.resume_from` и `nn.init_weights` взаимоисключающие: первый продолжает оптимизатор,
  второй только инициализирует веса с новым шагом 0.
- Продолжение имеет смысл только для чекпоинта, созданного этим механизмом. Старые запуски
  без `checkpoint.pt` можно использовать через `init_weights`, но шаг/оптимизатор в них не
  восстановятся.
- GBDT/CatBoost и бленды не используют шаговый цикл `train_nn`; для них продолжение
  бустинга — отдельная задача (в текущем механизме не покрыто).
