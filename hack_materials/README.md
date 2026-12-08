# Hack materials — Avito ML Cup 2026

Справочные материалы соревнования (документация и разбор — в `../hack_docs/`).
Данные соревнования и сырые бинарные архивы организаторов (`competition.zip`, `baseline.zip`,
PDF регламента, `sample_submission.parquet`) в репозитории не хранятся.

---

## Структура

```text
hack_materials/
├── README.md                        этот файл
├── baselines/
│   └── extracted/                   официальные бейзлайны организаторов
│       ├── README.md                инструкция от организаторов
│       ├── catboost_baseline.py     CatBoostRanker + YetiRank
│       ├── neural_baseline.py       Transformer над кандидатами
│       ├── calculate_metrics.py     NDCG / NDCG@10 / NDCG@30
│       ├── pyproject.toml           зависимости
│       └── uv.lock                  зафиксированные версии
├── sample_submission/
│   └── README.md                    описание формата сабмита
└── dataset/
    ├── README.md                    описание структуры полного датасета
    ├── download_dataset.sh          скрипт скачивания датасета
    ├── readme_from_archive.md       README из архива датасета
    ├── train_data.meta.json         метаданные memmap train
    ├── val_data.meta.json           метаданные memmap val
    └── test_data.meta.json          метаданные memmap test
```

---

## Запуск официальных бейзлайнов

```bash
# 1) окружение
cd baselines/extracted
uv sync --locked --no-config --default-index https://pypi.org/simple
source .venv/bin/activate

# 2) обучение (после распаковки данных соревнования)
python catboost_baseline.py train \
  --data /path/to/competition --output runs/catboost-01

# 3) сабмит
python catboost_baseline.py predict \
  --data /path/to/competition --model runs/catboost-01/model.cbm \
  --output runs/catboost-01/submission.parquet
```
