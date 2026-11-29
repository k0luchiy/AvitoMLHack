# Чекпоинты и продолжение обучения

Механизм общий для **всех конфигов, которые идут через `train()`**:

- нейросети (`nn.arch`: `decoder`, `mono_neuromorphic`, `feed_graph`, `decoupled`, `solo_transformer`);
- бустинг `lgbm_ranker` и `catboost_ranker`.

Он живёт в `src/avito_rank/training/nn.py` и `src/avito_rank/training/runner.py`; в конфиге
включается общим блоком `checkpoint`.

## Периодический чекпоинт

```python
checkpoint = dict(
    save_every=10000,   # нейросети: по умолчанию 10000; GBDT: сохранять каждые N деревьев
)
```

Нейросети пишут `runs/<id>/checkpoint.pt` (model, EMA, optimizer, step, best) и
`runs/<id>/model/model.pt` (лучшая по val модель). GBDT пишут `runs/<id>/checkpoint/`:
`booster.txt` (LightGBM) или `model.cbm` (CatBoost), `state.json` и `best_pred.npy`.
Финальный чекпоинт пишется всегда.

Для нейросетей те же параметры можно задавать в `nn.save_every` / `nn.resume_from`.

## Продолжить после краша

```python
checkpoint = dict(
    save_every=10000,
    resume_from="E-20261129-solo-pretrain",  # id или путь к чекпоинту
)
```

Для GBDT:

```python
checkpoint = dict(save_every=100, resume_from="E-20261114-cb-yetirank")
```

Новый конфиг должен иметь новый `experiment.id`; `resume_from` указывает на старый run.
Восстанавливаются модель, оптимизатор/бустер, номер шага/дерева и лучшие метрики.

## Дообучить на больший бюджет

Нейросеть 100k → 200k:

```python
checkpoint = dict(resume_from="E-...-100k", save_every=10000)

nn = dict(max_steps=200000)
```

GBDT 1000 → 2000 деревьев:

```python
checkpoint = dict(resume_from="E-...-1000", save_every=100)

model = dict(num_boost_round=2000)
```

Продолжение начинается с сохранённого шага/дерева, а не с нуля. У нейросетей cosine-LR
пересчитывается под новый `max_steps`; у GBDT новые деревья просто добавляются к бустеру.

## Ограничения

- Нейросети: поток данных после resume начинается заново (порядок шардов не
  воспроизводится побитово), но forward/backward уже пройденных шагов не повторяется.
- Нейросети: `nn.resume_from` и `nn.init_weights` взаимоисключающие.
- Старые запуски без `checkpoint.pt`/`checkpoint/` можно использовать через `init_weights`,
  но шаг и оптимизатор в них не восстановятся.
- Специализированные тренеры (`blend`, `tournament`, `cv`, `uncertainty`, `topk`, `risk`,
  `tabm`, `wild_guess`, `posthoc_router`) не используют общий шаговый цикл; для них
  продолжение не реализовано (это короткие/детерминированные стадии).
