# Data analysis — Avito ML Cup 2026

Полный воспроизводимый анализ данных соревнования: сырые сплиты, target, фичи,
корреляции, сдвиги train/val/test, сегменты, эмбеддинги, диагностика модели и ошибки.

## Как запустить

```bash
# из корня репозитория
bash analysis/run_all.sh
```

Или по шагам:

```bash
uv run --with-requirements analysis/requirements.txt python analysis/scripts/01_inventory.py
uv run --with-requirements analysis/requirements.txt python analysis/scripts/02_target.py
...
```

Зависимости анализа лежат в `analysis/requirements.txt` и не меняют основной
`pyproject.toml` проекта.

## Что нужно

- распакованный датасет в `$AVITO_DATA_DIR` (по умолчанию `../competition`, в конфиге
  указан `hack_materials/dataset/competition`);
- кэш признаков `v1` в `$AVITO_WORK_DIR/features/v1` (val/test и 40 train-шардов);
- обученный запуск `E-20261113-lgb-hist-v1` в `$AVITO_WORK_DIR/runs/`.

Пути и размеры сэмплов — в `analysis/config.yaml`.

## Артефакты

```text
analysis/outputs/
├── csv/        все таблицы
├── figures/    все графики
└── report/
    ├── report.md       итоговый отчёт со ссылками
    ├── report.html     self-contained HTML
    └── conclusions.md  краткие выводы
```

## Разделы

| Скрипт | Что делает |
|---|---|
| `01_inventory.py` | инвентаризация, схема, качество, коды |
| `02_target.py` | target rate, позитивы на ленту, срезы |
| `03_univariate.py` | распределения f1–f5, фич, missingness |
| `03b_history.py` | распределения типов/источников событий и категорий истории |
| `04_correlations.py` | Pearson/Spearman, MI, VIF, Cramér's V |
| `05_shift.py` | KS, PSI, adversarial validation |
| `06_segments.py` | NDCG и target rate по сегментам |
| `07_embeddings.py` | нормы, косинусы, PCA, nearest neighbours |
| `08_model_diagnostics.py` | importance, NDCG@k, permutation, ROC |
| `09_error_analysis.py` | худшие ленты, пропущенные позитивы, recall@k |
| `10_model_comparison.py` | лидерборд экспериментов и модель vs бейзлайны |
| `11_report.py` | сборка `report.md` |
| `12_feature_importance.py` | config-specific разбор `feature_importance.json`: топ признаков, группы, концентрация; в отчёт пишутся experiment id, путь и sha256 конфига, feature version и git state |
| `13_feature_research.py` | полное исследование фич: importance по всем запускам, стабильность, избыточность, NaN, сдвиг, рекомендации |
| `14_error_anatomy.py` | полный портрет NDCG-loss: позитивы vs негативы, инверсии, сегменты, confidence, худшие ленты |

## Feature importance по конкретному запуску

`feature_importance.json` зависит от конфига, версии признаков и модели, поэтому отчёт
генерируется для явно указанных experiment id и содержит их идентификацию:

```bash
uv run --with-requirements analysis/requirements.txt python analysis/scripts/12_feature_importance.py \
  E-20261116-lgb-item-stats-40 E-20261116-cv-stage2-blend40 --top 20
```

Результаты: `analysis/outputs/report/feature_importance_<E-id>.md`, общий
`feature_importance_comparison.md` и CSV в `analysis/outputs/csv/`.

## Полное исследование фич

`13_feature_research.py` собирает все запуски с `feature_importance.json`, разбивает их
на группы (ranking full-127, hist-v1, ablation, added features, stage2, binary relevance),
считает стабильность важных признаков, family shares, добавляет quality/correlation/VIF/shift
таблицы из предыдущих скриптов и пишет рекомендации:

```bash
uv run --with-requirements analysis/requirements.txt python analysis/scripts/13_feature_research.py
```

Результаты: `analysis/outputs/report/feature_research.md`,
`feature_research_*.csv` и графики `feature_research_*.png`.

## Анатомия ошибки

`14_error_anatomy.py` разбирает суммарный NDCG-loss базовой модели `E-20261116-blend-40-2`
на positive-side loss (точная потеря discount позитивов) и negative-side mechanism
(инверсии «негатив выше позитива», top-k occupancy), затем срезает по размеру ленты,
длине истории, числу позитивов, базовому rank, покрытию item stats, confidence и худшим лентам:

```bash
uv run python analysis/scripts/14_error_anatomy.py
```

Результаты: `analysis/outputs/report/error_anatomy.md`,
`error_anatomy_*.csv` и `error_anatomy.json`.

## Ограничения

- Детальная статистика train — по 40/512 шардов; val/test — полностью.
- Test-метки недоступны: анализ test только по фичам и пересечениям.
- Тяжёлые матрицы считаются на сэмплах (см. `config.yaml`), что указано в отчёте.
