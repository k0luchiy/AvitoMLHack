# 07. Официальные бейзлайны

**Архив:** `../hack_materials/baselines/baseline.zip` (37,2 КБ).
**Распаковано:** `../hack_materials/baselines/extracted/`.
**README внутри архива:** `extracted/README.md`.

---

## 7.1. Состав архива

| Файл | Назначение | Размер |
|---|---|---:|
| `catboost_baseline.py` | CatBoostRanker (YetiRank) | 7,4 КБ |
| `neural_baseline.py` | Transformer над множеством кандидатов | 11,4 КБ |
| `calculate_metrics.py` | NDCG / NDCG@10 / NDCG@30, public/private | 4,8 КБ |
| `pyproject.toml` | зависимости | 320 Б |
| `uv.lock` | зафиксированные версии | 71 КБ |
| `README.md` | инструкция | 10 КБ |

---

## 7.2. Зависимости

`pyproject.toml`:

```toml
[project]
name = "competition-baselines"
version = "0.1.0"
requires-python = ">=3.11,<3.12"
dependencies = [
    "catboost==1.2.10",
    "torch==2.10.0",
    "click==8.1.8",
    "numpy==1.26.4",
    "polars==1.14.0",
    "loguru==0.7.3",
]
```

- Python **3.11.x** (не 3.12+).
- Все зависимости — из публичного PyPI; внутренний PyPI Авито не нужен.
- `uv.lock` фиксирует версии.

### Установка

```bash
cd hack_materials/baselines/extracted
uv sync --locked --no-config --default-index https://pypi.org/simple
source .venv/bin/activate
```

`--no-config` отключает локальные конфиги uv; `--locked` сохраняет версии из `uv.lock`.

---

## 7.3. CatBoost-бейзлайн

### 7.3.1. Конфиг (снимок `src/train_ranker/defaults.py`)

```python
MODEL_PARAMS = {
    "boosting_type": "Plain",
    "max_ctr_complexity": 1,
    "objective": "YetiRank",
    "task_type": "GPU",
    "eval_metric": "NDCG:top=30;type=Base",
    "early_stopping_rounds": 100,
    "gpu_ram_part": 0.8,
    "learning_rate": 0.4,
    "num_trees": 2000,
    "random_state": 666,
    "l2_leaf_reg": 5,
    "nan_mode": "Min",
    "allow_writing_files": False,
    "thread_count": 8,
    "devices": "0",
}
FIT_PARAMS = {"verbose": 100, "use_best_model": True, "early_stopping_rounds": 50}
DATA_PARAMS = {"train_feeds": 0, "val_feeds": 0}
```

### 7.3.2. Признаки (9 штук)

| Признак | Тип | Как считается |
|---|---|---|
| `f1` | float | как есть |
| `f2` | float | как есть |
| `f3` | float | как есть |
| `f4` | float | как есть |
| `f5` | float | как есть |
| `category_id` | categorical | как есть |
| `embedding_dot` | float | `dot(user_embedding, item_embedding)` |
| `embedding_cosine` | float | `cos(user_embedding, item_embedding)` |
| `embedding_missing` | float | `1.0`, если `item_id__embedding_idx == -1` |

- `group_id = feed_id`.
- Для missing и нулевых векторов cosine = 0.
- **История, `pos`, `item_id`, `timestamp`, `user_id` не используются.**

### 7.3.3. Пайплайн данных

1. `pl.scan_parquet(sorted(impressions/*.parquet))`.
2. `select("feed_id", "user_embedding", ...)`.
3. `map_batches` считает `embedding_dot`, `embedding_cosine`, `embedding_missing` по каждой ленте.
4. `unnest` + `explode` разворачивает массивы кандидатов совместно.
5. `Pool(features, label=target, cat_features=["category_id"], group_id=feed_id)`.
6. `fit(train_pool, eval_set=val_pool)`.

### 7.3.4. Запуск

```bash
python catboost_baseline.py train \
  --data /path/to/competition --output runs/catboost-01

python catboost_baseline.py predict \
  --data /path/to/competition --model runs/catboost-01/model.cbm \
  --output runs/catboost-01/submission.parquet
```

- `--data` указывает на **корень** `competition/`, а не на `train/` или `test/`.
- `--output` не должен существовать: скрипт падает с `FileExistsError`.
- Обучение требует **CUDA GPU**; карта выбирается `CUDA_VISIBLE_DEVICES`.
- Predict работает на **CPU**.
- Для CPU-обучения: заменить `MODEL_PARAMS["task_type"]` на `"CPU"`, удалить `devices` и `gpu_ram_part`.

### 7.3.5. Выход

- `model.cbm` — модель.
- `run.json` — конфиг, параметры модели, признаки, `fit_params`, метрики:
  - `val_ndcg`
  - `val_ndcg_at_30`
  - `val_ndcg_at_10`
  - `train_feeds`, `train_candidates`
  - `val_feeds`, `val_candidates`
  - `trees`

Score — **сырое значение ранкера**, не вероятность.

### 7.3.6. Ограничения

- 9 признаков, история не используется.
- По умолчанию читает **полный train и val** (`DATA_PARAMS = 0` — без лимита). Для быстрых экспериментов поставить, например, `{"train_feeds": 10000, "val_feeds": 1000}`.
- Полный train — 246,7 млн кандидатов; нужен диск/память и GPU.
- `max_ctr_complexity=1` — сознательно упрощённый CatBoost.

---

## 7.4. Transformer-бейзлайн

### 7.4.1. Конфиг

```python
TRAIN_CONFIG = {
    "train_feeds": 0,
    "val_feeds": 0,
    "epochs": 5,
    "batch_size": 32,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "width": 64,
    "layers": 2,
    "dropout": 0.1,
    "seed": 42,
    "threads": 8,
}
```

### 7.4.2. Архитектура

| Часть | Реализация |
|---|---|
| User token | L2-нормализация 128-d `user_embedding` → `Linear(128, 64)` |
| Candidate token | `f1..f5` (5) + нормированный item-эмбеддинг (128) + missing-флаг (1) = 134; + `Embedding(category_count+1, 8)` = 142 → `Linear(142, 64)` |
| Контекст | `TransformerEncoder`: 2 слоя, 4 головы, FFN 128, dropout 0.1, `norm_first=True` |
| Score | `Linear(64, 1)`; `sigmoid` при predict |
| Параметров | **~85 тысяч** |

- Позиционных эмбеддингов нет.
- Токен пользователя и все кандидаты ленты взаимодействуют через self-attention.
- Padding исключён из attention-ключей, loss и сабмита.
- Словарь категорий строится **только по train**; неизвестная категория → нулевой эмбеддинг (`padding_idx=0`).
- Перестановка кандидатов переставляет scores с точностью до округления.

### 7.4.3. Обучение

- Один элемент `Dataset` — **целая лента**.
- `collate_feeds` добавляет padding.
- Перед эпохой ленты перемешиваются.
- Loss — **BCE по настоящим кандидатам**, без class weights и negative sampling.
- Лучшая эпоха по **val Logloss** сохраняется в `model.pt`.
- В `model.pt`: `state_dict`, `categories_mapping`, `epoch`, `model_params`.
- `run.json`: конфиг, история эпох, `best_val_logloss`, число кандидатов, число параметров.

### 7.4.4. Запуск

```bash
python neural_baseline.py --device cuda train \
  --data /path/to/competition --output runs/neural-01

python neural_baseline.py --device cuda predict \
  --data /path/to/competition --model runs/neural-01/model.pt \
  --output runs/neural-01/submission.parquet
```

- `--device` задаётся **перед** подкомандой (`train`/`predict`).
- Для CPU: `--device cpu`.
- `--output` не должен существовать.
- Predict восстанавливает размеры модели из checkpoint.
- При predict score = `sigmoid`, то есть вероятность.

### 7.4.5. Ограничения

- История не используется.
- Нет listwise-лосса — только BCE.
- Best epoch по Logloss, а не по NDCG.
- Batch — 32 **ленты**, а не 32 кандидата.
- На полном train может быть медленно на CPU.

---

## 7.5. `calculate_metrics.py`

### CLI

```bash
python calculate_metrics.py \
  --predictions runs/neural-01/submission.parquet \
  --answers /path/to/test_answers.parquet
```

### Вход

- `--predictions`: `feed_id, item_id, score`.
- `--answers`: `feed_id, item_id, target, leaderboard_split`.

### Проверки

- непустые и одинаковой длины;
- нет null;
- `score` конечные;
- `target ∈ {0,1}`;
- оба сплита `public` и `private`;
- каждая `feed_id` ровно в одном сплите;
- join 1:1 без пропусков.

### Выход

JSON с метриками `all`, `public`, `private`:
- `ndcg`
- `ndcg_at_10`
- `ndcg_at_30`
- `rows`, `groups`, `positives`, `groups_without_positives`
- `independent_numpy_check: "passed"`

---

## 7.6. Важные нюансы запуска

1. **`--data` — корень `competition/`**, не `train/` и не `test/`.
2. **`--output` не должен существовать** — иначе `FileExistsError`.
3. **`--device` у NN — перед подкомандой.**
4. **CatBoost train — GPU по умолчанию**; CPU требует правки конфига.
5. **CatBoost predict — CPU.**
6. **Полный train и val читаются по умолчанию**; для ограничения — `DATA_PARAMS` / `TRAIN_CONFIG`.
7. **`f1..f5` — уже нормализованные интерполированные бины**, обратного преобразования нет.
8. **int8 → float32** до вычислений.
9. **Item-эмбеддинги читаются из memmap и нормализуются при обращении**: хранение всей таблицы в float32 потребовало бы ~38,5 ГиБ только для train.
10. **`-1` — отсутствующий вектор**, не индекс.

---

## 7.7. Ожидаемые ресурсы

| Задача | CPU | GPU | RAM | Диск |
|---|---|---|---|---|
| CatBoost train (полный) | 8 потоков | нужна CUDA | зависит от Pool | полный train |
| CatBoost predict | да | нет | средняя | test |
| Transformer train | возможно, медленно | желательна | высокая (ленты в RAM) | полный train |
| Transformer predict | да | опционально | средняя | test |
| calculate_metrics | да | нет | низкая | answers + predictions |

Примечание: CatBoost `gpu_ram_part=0.8`, `devices="0"` — по умолчанию одна GPU.

---

## 7.8. Как расширять бейзлайн

Минимальные шаги:
1. Добавить в `candidate_dataset`/`CandidateData` историю (`history__*`).
2. Считать исторические признаки по каждой ленте (категории, близость эмбеддингов, типы/источники).
3. Добавить их в `FEATURES` / `features`.
4. Переобучить CatBoost и сравнить val NDCG.
5. Затем — listwise-лосс / трансформер с историей.

Подробный каталог фичей — в `../research/09_playbook_ranking_task.md`.

---

## 7.9. Чего в бейзлайнах нет

- истории пользователя;
- `pos`;
- `item_id`, `user_id`, `timestamp`;
- listwise-лосса (кроме YetiRank у CatBoost);
- candidate-to-candidate attention с историей;
- ансамблирования;
- кросс-валидации;
- time-holdout.

Это и есть пространство для улучшений.
