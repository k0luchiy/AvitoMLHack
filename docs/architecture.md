# Архитектура проекта

**Состояние:** финальная версия по итогам Avito ML Cup 2026 (91 гипотеза, 212 экспериментов, 343 теста).

## Принципы

1. **Эксперимент = конфиг, а не код.** Вся логика живёт в `src/avito_rank/`, эксперимент — это папка
   в `configs/E-YYYYMMDD-slug/` с описанием (`README.md`) и Python-конфигом (`config.py`), который
   наследует базовый или родительский эксперимент и переопределяет только отличия.
2. **Тяжёлое считается один раз.** Признаки кандидатов, временные item-статистики, матрицы совместных
   просмотров (`covis`), графовая диффузия (`gd1`) и Semantic IDs (`sid1`/`sid2`) кэшируются по
   неизменяемым версиям в `$AVITO_WORK_DIR`; эксперименты читают готовый кэш.
3. **Одна метрика, один протокол.** Отбор модели — по точной официальной `NDCG@all` на полном `val`
   (14 423 ленты); сравнение с baseline — парный бутстреп по лентам (95% CI), срезы по размеру ленты,
   длине истории и числу позитивов, плюс проверка на состаренном `aged-val` (имитация временного сдвига `test`).
4. **В git только код, конфиги и компактные отчёты.** Сырые данные, кэши, веса моделей и сабмиты —
   вне репозитория.

## Структура

```text
AvitoMLHack/
├── README.md                        обзор проекта, архитектуры, результаты и быстрый старт (EN)
├── HYPOTHESES.md                    реестр 91 гипотезы; таблица статусов/результатов генерируется автоматически
├── AGENTS.md / CONTRIBUTING.md      контракт разработки, правила валидации и анти-утечек
├── configs/                         212 экспериментов и базовые пресеты
│   ├── _base_/                      data.py, lgbm.py, catboost.py, nn_fast.py, posthoc.py
│   ├── _template_/                  шаблон README.md и config.py (tools/new_experiment.py)
│   └── E-YYYYMMDD-slug/
│       ├── README.md                гипотеза, изменения, критерий успеха, результаты (авто), решение
│       └── config.py                наследует _base_ или родительский эксперимент
├── src/avito_rank/                  вся логика проекта
│   ├── core/                        конфиги (наследование, --set), реестры, frontmatter, пути
│   ├── loaders/                     чтение parquet-шардов, memmap-эмбеддинги с маскированием -1
│   ├── features/                    FeatureBlock-блоки, билдер кэша, контекст ленты (_rk/_dm),
│   │                                item_stats, item_daily, user_cat_stats, covis, gd1, sid, tabular
│   ├── models/                      интерфейс RankingModel, LightGBM, CatBoost, Kumo-ICL, CVEnsemble
│   ├── nn/                          нейросетевые ранкеры (PyTorch):
│   │   ├── solo_transformer.py      SoloTransformerRanker (dual-stream, DynamicIntentRouter, DualScaleSet)
│   │   ├── decoupled.py             DecoupledTransformerRanker (HistoryEncoder -> Cross-Attn -> Set-Attn)
│   │   ├── feed_graph.py            FeedGraphRanker (гетерогенный граф U/H/C/Cat с edge-bias и PLE)
│   │   ├── mono_transformer.py      MonoTransformerRanker (единая последовательность, NeuromorphicSTM)
│   │   ├── model.py                 NNRanker (базовый трансформер истории + кандидатов, multi-task)
│   │   ├── tabm.py                  TabM + PLE табличный ранкер
│   │   ├── components.py            PLE-16, AgingAwareTabularEncoder, RMSNorm, SwiGLU, _feed_dm_rk
│   │   └── data.py                  потоковый загрузчик лент (spawn-воркеры, bucketing, multi-window)
│   ├── seq/                         causal HistorySASRec энкодер и экспорт seq-признаков
│   ├── losses/                      ListMLE, ListMLE-pos, listwise softmax, BCE, LambdaNDCG, hybrid
│   ├── metrics/                     точная NDCG / NDCG@k, recall@k, парный бутстреп, residual eval
│   ├── hooks/                       logger, early_stopping, MLflow (no-op без MLFLOW_TRACKING_URI)
│   ├── predictors/                  скоринг сплитов (GBDT/NN/blend/CV/residual), валидация сабмита
│   ├── tracking/                    MLflow (живое логирование и офлайн-досылка), синхронизация HYPOTHESES.md
│   └── training/                    раннеры: GBDT, NN (pretrain/finetune/val-CV), CV/Stage2, blend,
│                                    TabM, tournament, residual, uncertainty/risk, auxiliary tasks (H-088..H-091)
├── tools/                           CLI-утилиты
│   ├── build_features.py            сборка версионированного кэша признаков (multiprocessing)
│   ├── build_item_stats.py          временные holdout item-статистики только по train
│   ├── build_item_daily.py          дневная динамика объявлений (itd1)
│   ├── build_user_cat_stats.py      статистики пользователь × категория (train-only)
│   ├── build_covis.py               матрица совместных просмотров (cf1 / cf1-aged / cf1_w1)
│   ├── build_gd1.py / build_gd1_cache.py / diag_gd1.py   графовая 2-hop диффузия контента
│   ├── fit_rq_kmeans.py / build_sid_stats.py / build_sid_cache.py   Semantic IDs (sid1/sid2)
│   ├── fit_embedding_pca.py         PCA-проекция эмбеддингов (train-only)
│   ├── train_sasrec.py / export_sasrec_features.py   causal SASRec и экспорт признаков
│   ├── train.py                     единая точка входа для всех типов экспериментов
│   ├── launch.py                    единый запускатель: local, srun и sbatch (Slurm)
│   ├── predict.py                   инференс val/test (включая --oof и aged-val) и сборка сабмита
│   ├── compare_val.py               парный бутстреп любых двух val-предсказаний
│   ├── evaluate_residual.py         оценка residual-коррекции (H-087)
│   ├── validate_submission.py       проверка сабмита на соответствие sample_submission
│   ├── mlflow_sync.py               досылка локальных запусков в MLflow
│   ├── hypotheses.py                генерация и проверка консистентности HYPOTHESES.md
│   └── new_experiment.py            создание папки эксперимента из шаблона
├── analysis/                        воспроизводимый EDA, диагностика сдвигов и анатомия NDCG-ошибок
├── tests/                           343 автотеста (метрика, маскирование, фичи, все NN/GBDT, CV, CLI)
├── docs/  hack_docs/  research/     архитектурная документация, описание задачи, обзор RecSys Авито
└── pyproject.toml, uv.lock          окружение (uv + optional extras: dev, nn, catboost, mlflow, kumo)
```

Вне git:

```text
$AVITO_DATA_DIR  (по умолчанию ../competition)   распакованные данные соревнования
$AVITO_WORK_DIR  (по умолчанию ../work)
├── features/<version>/<split>/NNNN.parquet      кэш признаков, по шарду на исходный parquet
├── item_stats/                                  train-only статистики объявлений (until_<дата>, full)
├── covis/<version>/                             разреженные пары и memmap-индексы совместных просмотров
├── sid/<version>/                               RQ-KMeans кодовые книги и кластерные статистики
├── runs/<experiment id>/                        config.json, train.log, history.jsonl, model/, checkpoints/,
│                                                val_pred.parquet, test_pred.parquet, results.json
└── submissions/<experiment id>.parquet          проверенные сабмиты
```

## Поток данных

```text
competition/<split>/impressions/*.parquet ─┐
competition/<split>/item_embeddings ───────┤  tools/build_features.py  (+ build_covis / item_stats / sid)
                                           ▼
     ┌─ GBDT / TabM / Stage2: work/features/<version>/<split>/*.parquet (табличные признаки + _rk/_dm)
     └─ NN / Graph / Solo:    потоковое чтение сырых 128d-векторов + подклейка it_*/cf1 в nn/data.py
                                           │
                                           ▼
        LightGBM / CatBoost / FeedGraph / Decoupled / Solo  →  work/runs/<id>/val_pred.parquet
                                           │
                                           ▼
        training/blend.py (внутриленточный z-score)  →  training/cv.py (5-fold OOF Stage2 init_from)
                                           │
                                           ▼
        tools/predict.py  →  work/submissions/<id>.parquet (автопроверка по sample_submission)
```

## Семейства моделей

Проект реализует 4 основных ортогональных семейства ранкеров (попарная внутриленточная корреляция
Спирмена между семействами — `0.81–0.88`), а также ряд экспериментальных архитектур:

1. **GBDT (`models/lgbm.py`, `models/catboost_ranker.py`):** LightGBM (`lambdarank`, `rank_xendcg`,
   `binary`) и CatBoost (`YetiRank`) на 127 признаках (`v1` + `item_stats` + `cf1` + внутриленточный
   контекст `_rk`/`_dm`, а также `sid2` для холодных лент). Лучший GBDT-якорь: `0.37954` val NDCG.
2. **`FeedGraphRanker` (`nn/feed_graph.py`, H-065/H-073/H-074):** гетерогенный граф ленты с четырьмя
   типами узлов (`USER`, `HISTORY`, `CANDIDATE`, `CATEGORY`-хабы), типизированным attention с edge-bias
   (`cos`, `same_category`, `recency`), `PLE-16` и двухфазным `pretrain → finetune`. Лучший одиночный
   граф: `0.38579` val NDCG; сильнейший на пустой истории (`history=0`: `0.3748`).
3. **`DecoupledTransformerRanker` (`nn/decoupled.py`, H-077/H-081):** трёхступенчатый трансформер
   (`HistoryEncoder([U|H])` → `SoftPairPooling` + Cross-Attention `C → [U|H]` → Candidate Set-Attention
   `C ↔ C`) с `listwise_lambda_ndcg`. Лучший одиночный результат: `0.38765` val NDCG; доказанный второй
   источник статистически значимого прироста в ансамбле (`+0.00108` LOO).
4. **`SoloTransformerRanker` (`nn/solo_transformer.py`, H-078/H-083):** лучший одиночный ранкер
   (`0.39102` val NDCG, `0.38145` public LB). Включает:
   - `UserCandFusion` (билинейные подпространства + FiLM для устойчивости при `history=0`);
   - `DynamicIntentRouter` (`K=12` слотов намерений из истории);
   - `SoftPairPooling` + `EventConditionedCrossLayer` (edge-bias по `cos`, `same_cat`, `recency_bucket`,
     `h_type`, `h_source` и гибридные Softmax/HSTU головы);
   - `DualScaleSetLayer` (локальные внутрикатегорийные + глобальные головы по ленте);
   - разделённый скор `s_content + coverage_gate * delta_collab` с независимым дропаутом `cf`/`it`
     и двухфазным обучением (контентный претрейн на 2.39M лент → файнтюн на 17–19.09).
5. **Ансамблирование и 2-я ступень (`training/blend.py`, `training/cv.py`):** линейное смешивание
   внутриленточных z-скоров без ничьих (`0.39199–0.39251` val) и 5-fold OOF Stage2 LightGBM с
   `init_from` (`0.39229` val / `0.39201` aged-val / `0.38272` public LB).
6. **Дополнительные исследовательские модули:** `MonoTransformerRanker` (H-058), `TabM` + PLE (H-064),
   `HistorySASRec` (H-072), `Kumo-ICL` (H-039), pairwise-турнир top-30 (H-066), residual-коррекция
   (H-087), калибровка уверенности/риска (`uncertainty*`, H-037..H-049) и вспомогательные задачи
   предобучения (`history_revisit`, `masked_f123`, `same_item`, H-088..H-091).

## Как работать

```bash
uv sync --extra dev                      # базовое окружение; + --extra nn, --extra catboost, --extra mlflow
uv run pytest                            # 343 автотеста

# признаки (версия неизменяема; новые блоки или изменения кода блока = новая версия)
uv run python tools/build_features.py --split val
uv run python tools/build_features.py --split test
uv run python tools/build_features.py --split train --max-files 40 --workers 14

# создание и запуск эксперимента
uv run python tools/new_experiment.py my-exp --hypothesis H-NNN --owner <nick> --base E-20261113-lgb-hist-v1
uv run python tools/train.py configs/E-.../config.py --set data.train_files=3 model.num_boost_round=200  # смоук
uv run python tools/train.py configs/E-.../config.py          # полный запуск (обновляет README и HYPOTHESES.md)
uv run python tools/predict.py configs/E-.../config.py        # сабмит в work/submissions/
```

На кластере те же инструменты запускаются через `tools/launch.py` в режимах `local`, `srun` и `sbatch`.
Ресурсы задаются флагами Slurm, отдельно от конфигурации эксперимента. См. [`slurm.md`](slurm.md).

## Расширение

**Новый признак.** Класс в `src/avito_rank/features/blocks.py` (или отдельный модуль), наследник
`FeatureBlock`, с `@FEATURES.register("name")`. `compute(ctx)` возвращает `{колонка: массив длины M}`.
Общие тяжёлые величины (`ctx.sim` — косинус кандидат×история, `ctx.cand_unit`, `ctx.same_category`)
считаются один раз на ленту. Подклейка отдельной версии без пересчёта базового кэша выполняется через
`data.extra_feature_versions=["..."]` (соединение по `(feed_id, item_id)`, шард к шарду).

**Совместные просмотры (H-023).** `tools/build_covis.py` строит пары «пользователь × объявление» из
историй train (без меток, истории val/test не используются). Строки train с `--train-from` видят пары
строго до `--until`, val/test — пары всего train. Матрица хранится в `$AVITO_WORK_DIR/covis/<version>/`
и читается воркерами через memmap.

**Состаренный val (H-025).** На test статистики по train старше, чем на val (7–10 дней против 3–5).
Чтобы оценить модель в условиях test без переобучения, val пересчитывается с ранним cutoff:
```bash
uv run python tools/predict.py <config> --split val --output <file.parquet> \
  --set data.eval_item_stats_until=2026-09-11 'data.extra_feature_versions=["cf1-aged"]'
uv run python tools/compare_val.py A.parquet B.parquet
```
Для CV / Stage2 используется флаг `--oof` (честная out-of-fold оценка каждого фолда).

**Память и потоковая загрузка.**
- Табличный train грузится экономно (`load_table(..., lean=True)`): матрица `float32` заполняется по
  шардам без одновременного хранения полной таблицы признаков и numpy-матрицы в RAM.
- Нейросети (`nn/data.py`, `training/nn.py`) читают сырые шарды потоком с `spawn`-воркерами DataLoader
  (fork после инициализации пула потоков Polars может зависать), пуловым бакетированием по длине и
  поддержкой чекпоинтов/резюма (`docs/resume-training.md`, `docs/fast-experiments.md`).

**Новая модель / лосс / хук.** Регистрируются через декораторы `@MODELS.register("name")`,
`@LOSSES.register("name")`, `@HOOKS.register("name")`. `RankingModel.fit()` периодически вызывает
`runner.evaluate(step, predict_fn)` и останавливается по `runner.should_stop`.

**Обучение на val (CV) и Stage2.** Ключ `cv = dict(folds=5, seed=0, with_train=False)` переключает
`tools/train.py` на `training/cv.py` (разбиение по пользователям, OOF-оценка на полном val, ансамбль
фолдов `models/ensemble.py`). При `cv.init_from=<E-id>` модели фолдов обучаются предсказывать
остаточную поправку поверх базового скора (Stage2).

**In-context модель Kumo Relational (H-039).** `model = dict(type="kumo_icl", ...)` с `cv = dict(folds=5)`:
выборка контекста из остальных фолдов val, средний логит по `draws` наборам (extra `kumo`).

## MLflow

Источник правды — папка запуска `$AVITO_WORK_DIR/runs/<id>/`; MLflow — её зеркало. Сервер можно
поднять в любой момент и дослать прошлые запуски через `tools/mlflow_sync.py`. Подробно: [`mlflow.md`](mlflow.md).

```bash
uv sync --extra dev --extra mlflow
export MLFLOW_TRACKING_URI=https://mlflow.example.com
uv run python tools/mlflow_sync.py --dry-run
uv run python tools/mlflow_sync.py
```

Недоступный сервер не мешает обучению: проверка `/health` с таймаутом 5 с, предупреждение в логе,
идемпотентная дедупликация по `run_uid` при последующей досылке.

## Проверенные факты о данных

| Факт | Следствие |
|---|---|
| У событий истории **нет времени**, только порядок (0 — самое новое) | «возраст события», `decay_days` невозможны; давность = индекс |
| Ни один кандидат не встречается в своей истории (0 из 14 423 лент val) | признаки «товар уже в истории» всегда нули — не делать |
| В train сильный position bias: 6% позитивов на позициях 0–9, ~1% ниже | train ≠ распределение val/test; главный ориентир — val |
| `f1–f5` почти не коррелируют с `pos` (\|r\| ≤ 0.07) | это не скор прод-ранкера |
| В train ранг `item_id` и `embedding_idx` внутри ленты коррелирует с `pos` (≈0.41); в val/test — нет | сырые ID и индексы эмбеддингов запрещены (`tabular.NON_FEATURES`) |
| 65% кандидатов val (53.5% test) встречались в train; ~33% пользователей val/test есть в train | item-статистики по train полезны, только строгой holdout-схемой по времени |
| Даты (МСК): train 06–14.09 и 17–19.09 (15–16.09 почти пусто), val 22 и 24.09, test 26–29.09 | train → val/test — сдвиг во времени на 2–10 дней |
| Покрытие кандидатов статистиками: holdout по шардам — 93% train vs 65% val; holdout по времени (строки с 17.09, статистики до 15.09) — 61%, как у val | только временной holdout корректно отражает распределение val/test |
| Одиночные сигналы на val: случайно 0.290, `f1` 0.328, dot/cos `user↔item` 0.342, max-cos к истории 0.345 | история пользователя — главный источник сигнала |
| Официальный бейзлайн: val 0.3533 → public 0.3461 | сдвиг public ≈ val − 0.007…0.010 |
| Кандидаты val взяты из более широкого пула, чем топ-300 прод-ранкера (cos к пользователю 0.468 в val против 0.489 на позициях 200+ в train) | сдвиг train → val — это состав кандидатов, а не только порядок показа; «трудные» негативы уводят train дальше от val |
| В val/test событий типа 1 в истории не больше ~100–109; в train лимит до 200 (27.8% лент train > 114 событий против 0.8% val) | нейросетевым моделям нужно обрезать историю train до профиля val (`train_cap_t1`) |
| `f4`, `f5` — свойства объявления (разброс у одного товара 0.013–0.023), `f1`–`f3` — свойства пары «пользователь × объявление» | `f4`/`f5` переносимы по `item_id`, `f1`–`f3` — нет |
| `user_embedding` уникален для каждой ленты, в том числе у одного пользователя | нет утечки «из будущего» через эмбеддинг пользователя |
