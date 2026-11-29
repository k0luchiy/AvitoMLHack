# Архитектура проекта

**Статус:** черновик, 13 ноября 2026, ветка `feat/project-architecture`.

## Принципы

1. **Эксперимент = конфиг, а не код.** Вся логика живёт в `src/avito_rank/`, эксперимент — это папка
   в `configs/` с описанием (`README.md`) и Python-конфигом, который наследует базовый и меняет только своё.
2. **Тяжёлое считается один раз.** Признаки кандидатов кэшируются по версиям в `$AVITO_WORK_DIR`;
   эксперименты читают кэш, а не сырые данные.
3. **Одна метрика, один протокол.** Отбор модели — по точной официальной NDCG на полном val; сравнение
   с базовым экспериментом — парный бутстреп по лентам (val всего 14 423 ленты, шум заметен).
4. **В git только код, конфиги и маленькие отчёты.** Данные, кэш, модели, сабмиты — вне репозитория.

## Структура

```text
AvitoMLHack/
├── HYPOTHESES.md                    гипотезы; таблица статусов/результатов генерируется
├── configs/                         эксперименты
│   ├── _base_/                      общие базовые конфиги
│   │   ├── data.py                  версия признаков, блоки, сэмплинг train, контекст ленты
│   │   └── lgbm.py                  LightGBM lambdarank + хуки
│   ├── _template_/                  шаблон README.md и config.py (tools/new_experiment.py)
│   └── E-YYYYMMDD-slug/
│       ├── README.md                гипотеза, изменения, критерий успеха, результаты (авто), решение
│       └── config.py                наследует _base_ или другой эксперимент
├── src/avito_rank/                  вся логика
│   ├── core/                        конфиги (наследование, --set), реестры, пути
│   ├── loaders/                     чтение сплитов, memmap-эмбеддинги с маскированием -1
│   ├── features/                    блоки признаков, билдер кэша, контекст ленты, item-статистики, таблицы
│   ├── models/                      интерфейс RankingModel, LightGBM (дальше: CatBoost, NN)
│   ├── losses/                      ListMLE, listwise softmax, BCE (torch, extra `nn`)
│   ├── metrics/                     NDCG как в calculate_metrics.py, парный бутстреп
│   ├── hooks/                       logger, early stopping, MLflow (no-op без MLFLOW_TRACKING_URI)
│   ├── predictors/                  скоринг сплита, запись и проверка сабмита
│   ├── tracking/                    MLflow (живое и досылка), реестр гипотез (HYPOTHESES.md)
│   └── training/                    раннер: данные → модель + хуки → оценка → артефакты → README
├── tools/                           CLI общего назначения
│   ├── build_features.py            кэш признаков для сплита
│   ├── build_item_stats.py          item-статистики только по train
│   ├── train.py                     обучение эксперимента
│   ├── launch.py                    запуск Python-скриптов напрямую, через srun или sbatch
│   ├── predict.py                   сабмит на test (с проверкой)
│   ├── validate_submission.py       проверка любого сабмита перед загрузкой
│   ├── mlflow_sync.py               дослать в MLflow запуски, сделанные без сервера
│   ├── hypotheses.py                пересобрать / проверить таблицу HYPOTHESES.md
│   └── new_experiment.py            создать папку эксперимента из шаблона
├── tests/                           метрика против эталона, маскирование, конфиги, сабмит, признаки, лоссы
├── docs/  hack_docs/  research/     документация
└── pyproject.toml, uv.lock          окружение (uv)
```

Вне git:

```text
$AVITO_DATA_DIR  (по умолчанию ../competition)   распакованный competition.zip
$AVITO_WORK_DIR  (по умолчанию ../work)
├── features/<version>/<split>/NNNN.parquet      кэш признаков, по шарду на исходный parquet
├── item_stats/                                  train-only статистики объявлений (until_<дата>, full)
├── runs/<experiment id>/                        config.json, train.log, history.jsonl, model/,
│                                                val_pred.parquet, results.json, feature_importance.json
└── submissions/<experiment id>.parquet          проверенные сабмиты
```

## Поток данных

```text
competition/<split>/impressions/*.parquet ─┐
competition/<split>/item_embeddings ───────┤  tools/build_features.py (блоки, multiprocessing)
                                           ▼
             work/features/<version>/<split>/*.parquet   (одна строка = один кандидат)
                                           │  features.load_table: контекст ленты → item-статистики
                                           │  → сэмплинг негативов (только train)
                                           ▼
                    Table (X, y, группы)  →  models.*.fit(..., runner)  ← hooks
                                           │  runner.evaluate: NDCG на полном val, лучший шаг
                                           ▼
        work/runs/<id>/  +  таблица результатов в configs/<id>/README.md
                                           │  tools/predict.py
                                           ▼
                         work/submissions/<id>.parquet (проверен по sample_submission)
```

## Как работать

```bash
uv sync --extra dev                      # окружение; --extra nn для torch
uv run pytest                            # тесты

# признаки (версия неизменяема; новые блоки или изменения кода блока = новая версия)
uv run python tools/build_features.py --split val
uv run python tools/build_features.py --split test
uv run python tools/build_features.py --split train --max-files 40 --workers 14

# гипотеза — раздел H-NNN в HYPOTHESES.md; эксперимент для неё от существующего
uv run python tools/new_experiment.py lgb-item-stats --hypothesis H-003 --owner <ник> --base E-20261113-lgb-hist-v1
# правим configs/E-.../config.py и README.md (гипотеза и критерий успеха — до запуска)

uv run python tools/train.py configs/E-.../config.py          # результат пишется в README
uv run python tools/train.py configs/E-.../config.py --set data.train_files=3 model.num_boost_round=200
#   ^ смоук: отдельная папка <id>__smoke, README не трогается
uv run python tools/predict.py configs/E-.../config.py        # сабмит в work/submissions/
```

На кластере те же инструменты запускаются через `tools/launch.py` в режимах `srun` и `sbatch`.
Ресурсы задаются флагами Slurm, отдельно от конфигурации эксперимента. См. [инструкцию](slurm.md).

## Расширение

**Новый признак.** Класс в `src/avito_rank/features/blocks.py` (или отдельный модуль), наследник
`FeatureBlock`, с `@FEATURES.register("name")`. `compute(ctx)` возвращает `{колонка: массив длины M}`.
Общие тяжёлые величины (`ctx.sim` — косинус кандидат×история, `ctx.cand_unit`, `ctx.same_category`)
считаются один раз на ленту. Затем новая версия в `configs/_base_/data.py` или в конфиге эксперимента
и `tools/build_features.py --version vN --blocks ...`.
Чтобы не пересчитывать все блоки ради одного нового, кэш можно собрать только с новым блоком
(`tools/build_features.py --version v1-src1 --blocks history_source_recent`) и подклеить к основной версии:
`data.extra_feature_versions=["v1-src1"]` (соединение по `(feed_id, item_id)`, шард к шарду; версии неизменяемы).

**Совместные просмотры (H-023).** Признаки `cf_*` (`features/covis.py`) строятся не блоком, а отдельной версией:
`tools/build_covis.py --version cf1 --until 2026-09-15 --train-from 2026-09-17 --train-files 170`. Пары
«пользователь × объявление» берутся из историй train (меток нет; истории val/test не используются). Строки train
с `--train-from` видят пары из лент до `--until`, остальные строки train — NaN; val/test — пары всего train.
Подключается `data.extra_feature_versions=["cf1"]`, загрузчик требует `data.train_from >= --train-from`.
Матрица пар хранится в `$AVITO_WORK_DIR/covis/<version>/` (`.npy`, рабочие процессы читают её через memmap).

**Пользователь × категория (H-012).** `tools/build_user_cat_stats.py --until 2026-09-15` строит по показам train
(с метками) таблицы `$AVITO_WORK_DIR/user_cat_stats/until_<дата>.parquet` (строки train) и `full.parquet` (val/test):
показы, CTR пользователя в категории со сглаживанием к его CTR, отношение к его CTR, доля категории в его показах.
Подключается `data.user_cat_stats=True`; holdout как у item-статистик (`data.train_from` ≥ даты, проверяется).

**Состаренный val (H-025).** На test статистики по train старше, чем на val (7–10 дней против 3–5). Чтобы оценить
модель так, как её увидит test, val пересчитывается без переобучения: `tools/predict.py <config> --split val
--output <файл> --set data.eval_item_stats_until=2026-09-15 'data.extra_feature_versions=["cf1-aged"]'`
(версия `cf1-aged` — `tools/build_covis.py --version cf1-aged --pairs-version cf1 --aged-eval --splits val test`),
затем `tools/compare_val.py A.parquet B.parquet` — парный бутстреп по лентам val.

**Память.** Train грузится «экономно» (`load_table(..., lean=True)`): матрица float32 заполняется по шардам,
и колонки признаков шарда освобождаются сразу после копирования, так что полная таблица признаков и матрица
не лежат в памяти одновременно. Порядок строк тот же, что у обычной загрузки (проверяется тестом).

**Новая модель.** Класс в `src/avito_rank/models/`, наследник `RankingModel`, с `@MODELS.register("name")`.
`fit()` периодически вызывает `runner.evaluate(step, predict_fn)` и останавливается по `runner.should_stop`;
`save()/load()` пишут `model.json` с `type` и списком признаков.

**Новый хук.** Наследник `Hook` с `@HOOKS.register("name")`; подключается в `hooks = [...]` конфига.

**Обучение на val (CV).** Ключ `cv = dict(folds=5, seed=0, with_train=False)` в конфиге переключает
`tools/train.py` на `training/cv.py`: пользователи val делятся на фолды, модель фолда учится на остальных
лентах val (и на train, если `with_train`), предсказания отложенных лент (OOF) собираются в полный val,
лучший шаг выбирается один на все фолды. Результаты, срезы и бутстреп к baseline — как у обычного запуска;
модель — ансамбль фолдов (`models/ensemble.py`), на test берётся среднее. `data.stack_from=[<E-id>]`
добавляет скоры прошлых экспериментов признаками `stack__<id>` (val — `val_pred.parquet`, test —
`test_pred.parquet` из `tools/predict.py`); для train таких скоров нет, поэтому только с `with_train=False`.

При `cv.init_from=<E-id>` модели фолдов предсказывают поправку к базовому скору. Перед инференсом на
test запусти `tools/predict.py` для базового эксперимента: вторая ступень прибавит его `test_pred.parquet`
к средней поправке по ключам `(feed_id, item_id)`. На val `tools/predict.py` использует базовый
`val_pred.parquet`, но предсказывает всеми фолдами: для оценки бери `val_pred.parquet` самого
CV-запуска, записанный при обучении (OOF), а не результат повторного инференса.

**In-context модель Kumo Relational (H-039).** `model = dict(type="kumo_icl", ...)` вместе с `cv = dict(folds=5)`:
модель не обучается, «fit» фолда запоминает `draws` наборов контекста из лент остальных фолдов val (целые ленты,
все позитивы + до `neg_per_feed` негативов, до `context_rows` строк), скор — средний логит по наборам. На test
каждая модель фолда берёт первые `test_draws` наборов. Нужен extra `kumo` (`structured-data-models` 0.2.1, веса
`nvidia/Kumo-Relational` v1.0.1 скачиваются с Hugging Face при первом запуске) и GPU; только локально.

## MLflow

Источник правды — папка запуска `$AVITO_WORK_DIR/runs/<id>/`; MLflow — её зеркало. Поэтому сервер
можно поднять когда угодно: всё, что обучали до него, досылается тем же содержимым.

```bash
uv sync --extra dev --extra mlflow                     # клиент (mlflow-skinny + boto3 для S3/MinIO)
export MLFLOW_TRACKING_URI=https://mlflow.example.com   # без переменной хук ничего не делает
export MLFLOW_TRACKING_USERNAME=... MLFLOW_TRACKING_PASSWORD=...   # если на сервере auth
# export MLFLOW_EXPERIMENT_NAME=avito-mlcup2026         # по умолчанию

uv run python tools/train.py configs/E-.../config.py    # логирует во время обучения
uv run python tools/mlflow_sync.py --dry-run            # что ещё не на сервере
uv run python tools/mlflow_sync.py                      # дослать (смоук-запуски: --include-smoke)
```

| Что | Как называется |
|---|---|
| эксперимент MLflow | `avito-mlcup2026` |
| запуск | `<experiment id>-<commit7>` |
| теги | `experiment_id`, `hypothesis_id`, `owner`, `git_commit`, `git_branch`, `git_dirty`, `dataset_version`, `feature_version`, `cluster_job_id`, `baseline`, `smoke`, `run_uid` |
| параметры | `model`, `learning_rate`, `depth`, `iterations`, `seed`, `feature_set` + весь `model.*` и `data.*` |
| кривая обучения | `eval/ndcg`, `eval/ndcg_at_10`, `eval/ndcg_at_30` по шагам |
| итог (лучший шаг) | `val_ndcg`, `val_ndcg_at_10`, `val_ndcg_at_30`, `best_step`, `train_time_sec`, `delta_vs_baseline` (+CI), `slice.<срез>.<корзина>` |
| артефакты | `config.json`, `results.json`, `history.jsonl`, `train.log`, `feature_importance.json`, `uv.lock`, `experiment/README.md`, `model/` |

Недоступный сервер не мешает обучению: проверка `/health` с таймаутом 5 с, предупреждение в логе,
запуск остаётся локальным до `mlflow_sync.py`. Повторная синхронизация не дублирует запуски: на сервере
ищется завершённый запуск с тем же `run_uid` (id эксперимента + время старта).

## Проверенные факты о данных (13.11.2026)

| Факт | Следствие |
|---|---|
| У событий истории **нет времени**, только порядок (0 — самое новое) | «возраст события», `decay_days` невозможны; давность = индекс |
| Ни один кандидат не встречается в своей истории (0 из 14 423 лент val) | признаки «товар уже в истории» всегда нули — не делать |
| В train сильный position bias: 6% позитивов на позициях 0–9, ~1% ниже | train ≠ распределение val/test; главный ориентир — val |
| f1–f5 почти не коррелируют с `pos` (|r| ≤ 0.07) | это не скор прод-ранкера |
| В train ранг `item_id` и `embedding_idx` внутри ленты коррелирует с `pos` (≈0.41); в val/test — нет | сырые ID и индексы эмбеддингов не признаки (исключены в `tabular.NON_FEATURES`) |
| 65% кандидатов val встречались в train; ~33% пользователей val/test есть в train | item-статистики по train полезны, только holdout-схемой |
| Даты (МСК): train 06–14.09 и 17–19.09 (15–16.09 почти пусто), val 22 и 24.09, test 26–29.09 | train → val/test — сдвиг во времени на 2–10 дней |
| Покрытие кандидатов статистиками по train: holdout по шардам — 93% у строк train; val 65%, test 54% | holdout по шардам переоценивает статистики; holdout по времени (строки с 17.09, статистики до 15.09) — 61%, как у val |
| CTR в train падает с позицией монотонно: 7.8% (0–4), 3.6% (10–19), 1.6% (50–99), 1.0% (200+); новые объявления прод-ранкер ставит выше | признаки, связанные со скором прод-ранкера, в train учатся со смещением: `it_n` на строках train хуже случайного, на val — лучше |
| Одиночные сигналы на val: случайно 0.290, f1 0.328, dot/cos user↔item 0.342, max-cos к истории 0.345 | история — главный резерв |
| Официальный бейзлайн: val 0.3533 → public 0.3461 | public ≈ val − 0.007 |
| Кандидаты val взяты из более широкого пула, чем топ-300 прод-ранкера: у одних и тех же пользователей cos к пользователю 0.468 в val против 0.489 на позициях 200+ в train (15.11) | сдвиг train → val — это состав кандидатов, а не только порядок показа; «трудные» негативы уводят train дальше от val |
| В val/test событий типа 1 в истории не больше ~100–109; в train у половины таких лент лимит 200 (больше 114 событий — у 27.8% лент train против 0.8% val) (15.11) | сдвинуты счётчики истории (`h_cnt_t1`, `hist_len`, `cat_cnt*`), близости к истории — нет; моделям, читающим историю как последовательность, обрезать train до вида val |
| `f4`, `f5` — признаки объявления (разброс у одного объявления 0.013–0.023 при общем 0.28–0.31), `f1`–`f3` — пары «пользователь × объявление» (15.11) | `f4`/`f5` переносимы между лентами по `item_id`, `f1`–`f3` — нет |
| `user_embedding` свой у каждой ленты, в том числе у одного пользователя (15.11) | это не статический снимок; утечки «из будущего» через него нет |

## Что сознательно не сделано

- Автоматическая доставка кода и данных на кластер и распределённое обучение не предусмотрены.
- MLflow-сервер не развёрнут: клиентская часть готова (см. «MLflow»), проверена на локальном сервере.
- Нейросеть (`src/avito_rank/nn/`, `training/nn.py`, ключ конфига `nn`) читает сырые шарды сама и не использует кэш признаков бустинга; `uv sync --extra nn`. Воркеры DataLoader — только `spawn` (fork после старта пула потоков polars виснет).
- Чекпоинты и продолжение обучения (`nn.save_every`, `nn.resume_from`) для всех нейросетевых архитектур: см. `docs/resume-training.md`.
