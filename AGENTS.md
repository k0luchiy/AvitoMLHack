# AGENTS.md — контракт для AI-агентов

**Область действия:** весь репозиторий `AvitoMLHack`.
**Читать полностью перед любым действием.**
**Если правило конфликтует с задачей — остановись и задай вопрос, а не обходи правило.**

---

## 0. Контекст

Репозиторий команды на **Avito ML Cup 2026 «Персональное ранжирование»**.
Здесь лежат:

- `hack_docs/` — документация хакатона, регламент, данные, метрика;
- `research/` — исследование рекомендательных систем Авито;
- `hack_materials/` — регламент, бейзлайны, скрипты, метаданные;
- `hypotheses/` — гипотезы (появятся);
- `experiments/` — эксперименты (появятся);
- `src/`, `scripts/` — общий код и инструменты (появятся).

**Данные, модели, предсказания и большие артефакты в git не хранятся.**

---

## 1. Жёсткие правила (never violate)

1. **`main` защищён.** Никаких прямых пушей в `main`. Только ветка + Pull Request.
2. **Одна задача = одна ветка** от свежего `main`. Не веди «личную ветку навсегда».
3. **Не коммить:** данные, `competition/`, `*.zip`, `sample_submission.parquet`, модели (`*.cbm`, `*.pt`, `*.onnx`), предсказания, `mlruns/`, `reports/`, `artifacts/`, `submissions/`, логи, секреты, `.env`.
4. **Перед началом работы синхронизируйся** с `origin/main` (см. §2).
5. **Не редактируй чужие** гипотезы, эксперименты, `meta.yaml`, `results/` и `analysis.md`.
6. **Не редактируй сгенерированные отчёты** (`reports/`) вручную — они пересобираются скриптом.
7. **У каждого эксперимента** должен быть `hypothesis` (ID) и `meta.yaml`.
8. **У каждого запуска обучения** должен быть MLflow run с обязательными тегами (см. §8).
9. **Не отправляй cluster job** без разрешения runner'а (см. §9).
10. **Не раскрывай решение публично** до финальной стадии конкурса (п. 5.5 регламента; безопасно — до 09.12.2026 12:00 MSK).
11. **Перед коммитом** прогони валидацию (см. §11).
12. **Фиксируй воспроизводимость:** commit, seed, data version, точную команду запуска.

---

## 2. Перед началом работы

```bash
git fetch --prune
git switch main
git pull --ff-only
# когда появится Makefile:
# make index
```

Затем прочитай:

1. `docs/development-process.md` — процесс разработки.
2. `docs/mlflow.md` — правила трекинга.
3. `hypotheses/` — нет ли уже такой гипотезы.
4. `experiments/` — нет ли уже такого эксперимента.
5. `hack_docs/01_competition.md` и `hack_docs/04_dataset.md` — если работаешь с данными.

Если `main` грязный или pull не проходит — **не начинай работу**, сообщи о проблеме.

---

## 3. Ветки

| Тип работы | Ветка | Пример |
|---|---|---|
| Эксперимент | `exp/<E-ID>-<slug>` | `exp/E-20261113-hist-cosine-a1` |
| Гипотеза/анализ | `hyp/<H-ID>-<slug>` | `hyp/H-20261113-history-cosine` |
| Общий код | `feat/<slug>` | `feat/shared-features-v2` |
| Багфикс | `fix/<slug>` | `fix/metric-tie-break` |
| Документация | `docs/<slug>` | `docs/mlflow-setup` |
| Инфраструктура | `chore/<slug>` | `chore/uv-lock-update` |

Правила:

- ветка живёт **1–3 дня**;
- перед PR — `git rebase origin/main`;
- один владелец на ветку;
- после merge ветку удалить;
- не переиспользуй смердженную ветку;
- не делай force-push в общую ветку; force-push только в свою личную ветку и после согласования;
- не переписывай историю уже опубликованной ветки без необходимости.

---

## 4. Коммиты

Формат:

```text
<type>(<scope>): <short imperative summary>
```

Типы: `exp`, `hyp`, `feat`, `fix`, `docs`, `chore`, `test`.

Примеры:

```text
exp(E-20261113-hist-cosine-a1): add history cosine features
hyp(H-20261113-history-cosine): propose cosine features
feat: add shared metric module
fix(metric): handle pessimistic ties
docs: describe MLflow conventions
```

Требования:

- один коммит — одно логическое изменение;
- не коммить сгенерированные файлы;
- не коммить секреты;
- сообщение объясняет **что** и **зачем**, а не «update».

---

## 5. Гипотезы

Файл: `hypotheses/H-<ID>-<slug>.md`.
Шаблон: `docs/templates/hypothesis.md`.

Обязательно:

- frontmatter с `id`, `title`, `status`, `owner`, `created`, `updated`, `tags`, `experiments`, `success_criteria`;
- **success criteria пишутся до запуска**;
- секции: Motivation, Assumption, Method, Risks, Results, Decision.

Статусы:

```text
proposed → running → supported | refuted | inconclusive → archived
```

Правила:

- один файл = одна гипотеза;
- не редактируй чужую гипотезу без согласования;
- при завершении эксперимента обнови `experiments` и `Results`;
- решение фиксируется в `Decision`.

---

## 6. Эксперименты

Папка: `experiments/E-<ID>-<slug>/`.
Шаблоны: `docs/templates/experiment-*.yaml`.

Минимальный состав:

```text
experiments/E-.../
├── meta.yaml       # статус, владелец, commit, MLflow run, метрики
├── config.yaml     # параметры модели и фичей
├── job.yaml        # запуск на кластере
├── README.md       # что и зачем
├── code/           # entrypoint и локальный код
└── results/
    ├── metrics.json
    └── analysis.md
```

Статусы:

```text
draft → queued → running → succeeded | failed → analyzed → archived
```

Правила:

- **один эксперимент = один конфиг + один seed**; вариации — новый `E-ID`;
- `meta.yaml` обновляет только владелец;
- `failed` — тоже результат, его не удаляют;
- большие артефакты — в объектное хранилище, в `meta.yaml` только `uri` + `sha256`;
- `metrics.json` и `analysis.md` — маленькие, коммитятся.

---

## 7. Pull Request

Шаблон: `.github/pull_request_template.md`.

Требования:

- заголовок: `exp(E-...): ...`, `feat: ...`, `fix: ...`;
- в описании: ссылка на гипотезу, ID эксперимента, что изменено, как проверено, результаты, где артефакты;
- PR должен быть **small**; общие изменения (`src/`, `scripts/`, зависимости) — отдельным PR;
- CI зелёный;
- минимум **1 approve** (автор не аппрувит свой PR);
- merge — **squash**;
- после merge ветку удалить.

Перед открытием PR:

```bash
git fetch origin
git rebase origin/main
# make validate
git push -u origin HEAD
```

---

## 8. MLflow

MLflow — **слой телеметрии**, не планировщик и не замена git.
Подробно: `docs/mlflow.md`.

Обязательные теги запуска:

```text
experiment_id, hypothesis_id, owner, git_commit, git_branch,
dataset_version, cluster_job_id
```

Обязательные параметры:

```text
model, learning_rate, depth, iterations, seed, feature_set
```

Обязательные метрики:

```text
val_ndcg, val_ndcg_at_10, val_ndcg_at_30, public_ndcg,
train_time_sec, inference_ms
```

Обязательные артефакты:

```text
config.yaml, uv.lock, train.log, results/analysis.md, model
```

Правила:

- `meta.yaml` содержит `mlflow.run_id` и `mlflow.model_uri`;
- не логируй секреты и персональные данные;
- большие артефакты — в S3/MinIO, не в Postgres;
- агент читает результаты через API (`mlflow.search_runs`), а не только через UI.

---

## 9. Кластер

- Запуск описывается декларативно в `experiments/<E-ID>/job.yaml`.
- Отправляет job **runner** (человек/CI) или `scripts/submit_job.py`, если разрешено.
- Идемпотентность: ключ = `E-ID`; если `cluster.job_id` уже заполнен — повторно не отправлять.
- Job пишет результаты в объектное хранилище, **не в git-рабочую директорию**.
- После завершения — `sync_results.py` (когда появится) забирает `metrics.json` и обновляет `meta.yaml`.
- Логи: cluster logs + `train.log` как MLflow artifact.

---

## 10. Данные и артефакты

- Данные — вне git; путь через `AVITO_DATA_DIR`.
- Версия данных: `dataset_version` (например, `avito-mlcup-2026-2026-10-28`).
- Не считай статистики по val/test.
- Не используй `target` как признак.
- `pos` — только train; на val/test не тащить.
- Артефакты > 2 МБ — не в git.
- После конкурса данные удалить (п. 10.4 регламента).

---

## 11. Definition of done

Эксперимент считается завершённым, когда:

- [ ] `hypotheses/H-...md` обновлена (статус, результаты, решение);
- [ ] `experiments/E-.../meta.yaml` заполнен: статус, метрики, MLflow run, вывод;
- [ ] `results/metrics.json` и `results/analysis.md` написаны;
- [ ] MLflow run существует и содержит обязательные теги/метрики/артефакты;
- [ ] валидация проходит;
- [ ] PR открыт/обновлён и соответствует шаблону;
- [ ] артефакты лежат в storage, в git только ссылки;
- [ ] ветка перебазирована на `origin/main`.

---

## 12. Конфликты

- Сначала `git rebase origin/main`, не `merge`.
- Конфликт в своём файле — реши сам.
- Конфликт в чужом файле — согласуй с владельцем.
- Конфликт в сгенерированном файле — **не разрешай вручную**, перегенерируй.
- Конфликт в `src/`, `scripts/`, `pyproject.toml`, `uv.lock` — координация с maintainer'ом.
- Если сомневаешься — остановись и спроси.

---

## 13. Комплаенс конкурса

- Решение — собственная разработка.
- Сторонний код — только под лицензией, допускающей коммерческое использование.
- Не раскрывать решение публично до финальной стадии.
- Не публиковать чужие данные и секреты.
- После конкурса удалить полученные данные.

---

## 14. Ссылки

- `docs/development-process.md` — полный процесс.
- `docs/mlflow.md` — MLflow.
- `docs/templates/` — шаблоны.
- `hack_docs/` — документация хакатона.
- `research/` — исследование.
