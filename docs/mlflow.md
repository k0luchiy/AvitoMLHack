# MLflow: трекинг запусков

**Статус:** рабочая версия, 13 ноября 2026.
**Связанные документы:** `../AGENTS.md`, `development-process.md`.

---

## 1. Роль MLflow

MLflow — **слой телеметрии и реестр моделей**.

Он **не**:

- запускает обучение на кластере;
- заменяет git;
- хранит решения и гипотезы;
- гарантирует воспроизводимость сам по себе.

Он **да**:

- хранит параметры, метрики, шаги, графики;
- хранит артефакты (модели, логи, конфиги);
- позволяет сравнивать запуски;
- даёт API для агентов;
- ведёт реестр моделей.

Правило:

> **git** — что и зачем делаем.
> **MLflow** — что получилось при запуске.
> **Storage** — большие файлы.

---

## 2. Схема

```text
Cluster job / laptop
        │  mlflow client
        ▼
MLflow Tracking Server ──> PostgreSQL
        │
        └──> S3 / MinIO (artifacts)
```

- Tracking Server — stateless;
- PostgreSQL — backend store (не SQLite);
- S3/MinIO — artifact store;
- reverse proxy + auth;
- cluster → server по HTTPS.

---

## 3. Именование

### 3.1. Experiment

Один на проект:

```text
avito-mlcup2026
```

Не создавай experiment на ветку или гипотезу — будет мусор. Для группировки используй теги.

### 3.2. Run name

```text
<E-ID>-<commit7>
```

Пример:

```text
E-20261113-hist-cosine-a1-d2e7e6a
```

### 3.3. Обязательные теги

```text
experiment_id     = E-20261113-hist-cosine-a1
hypothesis_id     = H-20261113-history-cosine
owner             = k0luchiy
git_commit        = d2e7e6a...
git_branch        = exp/E-20261113-hist-cosine-a1
dataset_version   = avito-mlcup-2026-2026-10-28
cluster_job_id    = 123456
```

### 3.4. Обязательные параметры

```text
model, learning_rate, depth, iterations, seed, feature_set
```

### 3.5. Обязательные метрики

```text
val_ndcg, val_ndcg_at_10, val_ndcg_at_30, public_ndcg,
train_time_sec, inference_ms
```

### 3.6. Обязательные артефакты

```text
config.yaml
uv.lock
train.log
results/analysis.md
model
```

---

## 4. Логирование в коде

```python
import os
import mlflow

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mlflow.set_experiment("avito-mlcup2026")

with mlflow.start_run(run_name=f"{EXP_ID}-{COMMIT[:7]}") as run:
    mlflow.set_tags({
        "experiment_id": EXP_ID,
        "hypothesis_id": HYP_ID,
        "owner": OWNER,
        "git_commit": COMMIT,
        "git_branch": BRANCH,
        "dataset_version": DATASET_VERSION,
        "cluster_job_id": os.environ.get("SLURM_JOB_ID", ""),
    })

    mlflow.log_params({
        "model": "catboost",
        "learning_rate": cfg["lr"],
        "depth": cfg["depth"],
        "iterations": cfg["iterations"],
        "seed": cfg["seed"],
        "feature_set": "history_v1",
    })

    mlflow.log_artifact("config.yaml")
    mlflow.log_artifact("uv.lock")

    for epoch in range(cfg["epochs"]):
        train_one_epoch(...)
        val_ndcg = evaluate(...)
        mlflow.log_metrics({"val_ndcg": val_ndcg}, step=epoch)

    mlflow.log_metrics({
        "val_ndcg": best_val_ndcg,
        "val_ndcg_at_10": best_val_ndcg_10,
        "val_ndcg_at_30": best_val_ndcg_30,
        "train_time_sec": train_time,
        "inference_ms": inference_ms,
    })

    mlflow.log_artifact("train.log")
    mlflow.log_artifact("results/analysis.md")

    # MLflow 3.x: name="model"
    # MLflow 2.x: artifact_path="model"
    mlflow.catboost.log_model(
        model,
        name="model",
        registered_model_name="avito-catboost",
    )

    mlflow.set_tag("mlflow.note.content", "H-...: history cosine features")
```

### 4.1. Логи

MLflow **не перехватывает stdout** автоматически.

Практика:

- писать `train.log` файлом;
- в конце — `mlflow.log_artifact("train.log")`;
- live-логи — в cluster logs;
- при необходимости — `mlflow.log_text(...)` порциями.

### 4.2. Большие артефакты

- модели — через `log_model`;
- предсказания и большие `.parquet` — в S3, в MLflow только URI;
- не логировать гигабайты в Postgres.

---

## 5. Связь с git

В `experiments/E-.../meta.yaml`:

```yaml
mlflow:
  tracking_uri: https://mlflow.example.com
  experiment_name: avito-mlcup2026
  run_id: 4f2c1a9e...
  model_uri: models:/avito-catboost/3
```

Правила:

- `run_id` появляется после запуска;
- `model_uri` — после регистрации модели;
- ссылка на run — в PR;
- тег `git_commit` в MLflow — обязателен.

---

## 6. Как агент читает результаты

### 6.1. Поиск запусков

```python
import mlflow

runs = mlflow.search_runs(
    experiment_names=["avito-mlcup2026"],
    filter_string="tags.hypothesis_id = 'H-20261113-history-cosine'",
    order_by=["metrics.val_ndcg DESC"],
)

print(runs[[
    "run_id",
    "tags.experiment_id",
    "tags.git_commit",
    "metrics.val_ndcg",
    "metrics.public_ndcg",
]])
```

### 6.2. Лучший запуск

```python
best = runs.iloc[0]
run_id = best["run_id"]
val_ndcg = best["metrics.val_ndcg"]
```

### 6.3. Скачать артефакт

```python
mlflow.artifacts.download_artifacts(
    run_id=run_id,
    artifact_path="train.log",
    dst_path="./tmp",
)
```

### 6.4. Синхронизация в git

```bash
# когда появится:
python scripts/sync_mlflow.py --experiment E-20261113-hist-cosine-a1
```

Скрипт:
- находит run по тегу `experiment_id`;
- забирает метрики;
- обновляет `meta.yaml`;
- пишет `results/metrics.json`;
- не трогает чужие эксперименты.

---

## 7. Реестр моделей

Для хакатона достаточно:

- `avito-catboost`;
- `avito-transformer`;
- версии;
- алиасы `challenger` / `champion`;
- финальный сабмит ссылается на `model_uri`.

Правила:

- не регистрировать каждую промежуточную модель;
- регистрировать только кандидатов в финальное решение;
- `champion` меняется только по решению команды.

---

## 8. Воспроизводимость

Логировать обязательно:

- `git_commit`, `git_branch`, `git_dirty`;
- `config.yaml`, `uv.lock`;
- версию Python и ключевых пакетов;
- `dataset_version` + хэш `readme_from_archive.md`/`data.meta`;
- `seed`;
- параметры модели;
- метрики по эпохам и финальные;
- `train.log`;
- ресурсы (`nvidia-smi`, CPU/RAM);
- `model` с signature.

---

## 9. Деплой и эксплуатация

### 9.1. Минимальный self-hosted

- VM;
- Docker Compose: `mlflow`, `postgres`, `minio`;
- reverse proxy + auth;
- бэкапы Postgres и bucket.

### 9.2. Требования

| Параметр | Значение |
|---|---|
| Backend store | PostgreSQL |
| Artifact store | S3/MinIO |
| Auth | basic auth/OIDC |
| Сеть | HTTPS, whitelist |
| Retention | политика удаления старых run’ов |
| Секреты | env/secret manager |

### 9.3. Кластер

Job получает:

```text
MLFLOW_TRACKING_URI
MLFLOW_EXPERIMENT_NAME
MLFLOW_TRACKING_USERNAME / PASSWORD (если есть auth)
```

и логирует в общий сервер.

---

## 10. Антипаттерны

1. Локальный `mlruns/` на каждом узле.
2. SQLite для команды.
3. Логирование больших файлов в Postgres.
4. Нет `experiment_id` в тегах.
5. MLflow как единственный источник правды.
6. Сотни безымянных run’ов.
7. Секреты в params.
8. Нет `git_commit`.
9. MLflow вместо планировщика.
10. Логи только в UI.

---

## 11. Чек-лист запуска

- [ ] `MLFLOW_TRACKING_URI` задан;
- [ ] experiment `avito-mlcup2026`;
- [ ] run name `<E-ID>-<commit7>`;
- [ ] теги `experiment_id`, `hypothesis_id`, `owner`, `git_commit`, `dataset_version`;
- [ ] параметры модели;
- [ ] метрики по эпохам и финальные;
- [ ] `config.yaml`, `uv.lock`, `train.log`, `analysis.md`;
- [ ] модель залогирована;
- [ ] `run_id` записан в `meta.yaml`.
