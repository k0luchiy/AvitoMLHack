# Чекпоинты и продолжение обучения

Механизм общий для **всех конфигов, которые идут через `train()`**:

- нейросети (`nn.arch`: `decoder`, `mono_neuromorphic`, `feed_graph`, `decoupled`, `solo_transformer`);
- бустинг `lgbm_ranker` и `catboost_ranker`.

Включается общим блоком `checkpoint`.

## Что сохраняется

```python
checkpoint = dict(
    save_every=10000,   # нейросети: шаги; GBDT сохраняет на каждом eval
    keep_last=2,        # сколько последних step-чекпоинтов хранить (1–3)
    save_best=True,     # отдельный чекпоинт лучшего шага
)
```

### Нейросети

```text
runs/<id>/checkpoints/
  step_000100000.pt       # последние keep_last шагов
  step_000110000.pt
  best_step_000150000.pt  # лучший по val, один файл
```

`step_*.pt` — полное состояние: model, EMA, optimizer, step, `best`, `best_pred`.
`best_step_*.pt` — то же, но с весами лучшего шага.

### GBDT / CatBoost

```text
runs/<id>/checkpoints/
  step_000000100/  {booster.txt | model.cbm, state.json, best_pred.npy}
  step_000000200/
  best_step_000000150/
```

`state.json` содержит `step`, лучшие метрики и `num_boost_round`; имя папки сразу
показывает шаг/дерево.

## Продолжить после краша

```python
checkpoint = dict(
    save_every=10000,
    keep_last=2,
    resume_from="E-20261129-solo-pretrain",  # последний step_* из run
)
```

Можно указать конкретный файл/папку:

```python
resume_from="E-.../checkpoints/step_000100000.pt"
resume_from="E-.../checkpoints/best_step_000150000.pt"
resume_from="E-.../checkpoints/best_step_000000150"
```

## Дообучить на больший бюджет

Нейросеть 100k → 200k:

```python
checkpoint = dict(resume_from="E-...-100k", save_every=10000, keep_last=2)

nn = dict(max_steps=200000)
```

GBDT 1000 → 2000 деревьев:

```python
checkpoint = dict(resume_from="E-...-1000", save_every=100, keep_last=2)

model = dict(num_boost_round=2000)
```

Продолжение начинается с сохранённого шага/дерева. У нейросетей cosine-LR
пересчитывается под новый `max_steps`; у GBDT новые деревья добавляются к бустеру.

## Ограничения

- Нейросети: после resume поток данных начинается заново (порядок шардов не
  воспроизводится побитово), но forward/backward пройденных шагов не повторяется.
- Нейросети: `resume_from` и `init_weights` взаимоисключающие.
- Старые запуски без `checkpoints/` можно использовать через `init_weights`, но шаг и
  оптимизатор в них не восстановятся.
- Специализированные тренеры (`blend`, `tournament`, `cv`, `uncertainty`, `topk`, `risk`,
  `tabm`, `wild_guess`, `posthoc_router`) не используют общий шаговый цикл; для них
  продолжение не реализовано.
