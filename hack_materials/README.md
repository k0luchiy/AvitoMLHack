# Hack materials — Avito ML Cup 2026

Скачанные материалы соревнования. Документация — в `../hack_docs/`.

**Снимок:** 12 ноября 2026.

---

## Структура

```text
hack_materials/
├── README.md                        этот файл
├── rules/
│   └── Rules_Avito_tech_ML_cup_2026.pdf    официальный регламент, 12 стр.
├── baselines/
│   ├── baseline.zip                 официальный архив (37,2 КБ)
│   └── extracted/
│       ├── README.md                инструкция от организаторов
│       ├── catboost_baseline.py     CatBoostRanker + YetiRank
│       ├── neural_baseline.py       Transformer над кандидатами
│       ├── calculate_metrics.py     NDCG / NDCG@10 / NDCG@30
│       ├── pyproject.toml           зависимости
│       └── uv.lock                  зафиксированные версии
├── sample_submission/
│   └── sample_submission.parquet    шаблон на test (2 904 806 строк)
└── dataset/
    ├── README.md                    как скачать полный датасет
    ├── download_dataset.sh          скрипт скачивания
    ├── readme_from_archive.md       README из competition.zip
    ├── train_data.meta.json         метаданные memmap train
    ├── val_data.meta.json           метаданные memmap val
    └── test_data.meta.json          метаданные memmap test
```

---

## Что скачано

| Файл | Размер | SHA256 (начало) |
|---|---:|---|
| `rules/Rules_Avito_tech_ML_cup_2026.pdf` | 150 КБ | `a5701062…` |
| `baselines/baseline.zip` | 37,2 КБ | `0bcbed69…` |
| `sample_submission/sample_submission.parquet` | 16,8 МБ | `7837aabc…` |
| `dataset/readme_from_archive.md` | 12 КБ | `ff1520b4…` |

Полные суммы — в `../hack_docs/raw/SHA256SUMS.txt`.

---

## Что НЕ скачано

**`competition.zip` — 19 246 962 474 байт (19,25 ГБ).**
Причина: на диске было ~2,2 ГБ свободно. См. `dataset/README.md` и `dataset/download_dataset.sh`.

---

## Быстрый старт

```bash
# 1) окружение
cd baselines/extracted
uv sync --locked --no-config --default-index https://pypi.org/simple
source .venv/bin/activate

# 2) данные (после скачивания и распаковки competition.zip)
python catboost_baseline.py train \
  --data /path/to/competition --output runs/catboost-01

# 3) сабмит
python catboost_baseline.py predict \
  --data /path/to/competition --model runs/catboost-01/model.cbm \
  --output runs/catboost-01/submission.parquet
```

---

## Проверка целостности

```bash
cd hack_materials
sha256sum -c ../hack_docs/raw/SHA256SUMS.txt
```
