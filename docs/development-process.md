# Процесс разработки и взаимодействия

**Статус:** рабочая версия, 13 ноября 2026.
**Для кого:** все участники команды и их AI-агенты.
**Связанные документы:** `../AGENTS.md`, `mlflow.md`, `templates/`.

---

## 1. Цели процесса

1. **Параллельная работа без конфликтов.** Несколько человек и агентов могут вести разные эксперименты одновременно.
2. **Воспроизводимость.** Любой результат можно повторить по commit + config + seed + data version.
3. **Аудит.** Понятно, кто, когда и зачем запускал эксперимент и что получилось.
4. **Маленькие PR.** Изменения легко ревьюить и откатывать.
5. **Единый источник правды.** Код и решения — в git, телеметрия — в MLflow, большие файлы — в storage.
6. **Agent-friendly.** Все правила и шаблоны лежат в файлах, а не в головах.

---

## 2. Базовые принципы

| Принцип | Что значит |
|---|---|
| Trunk-based | `main` всегда рабочая; работа в коротких ветках |
| Одна задача = одна ветка | не смешивай эксперимент и рефакторинг |
| Один файл = одна сущность | `H-...md` на гипотезу, папка на эксперимент |
| Append-only | не переписывай чужие результаты, пиши свои |
| Генерируемое не редактируется | `reports/` собирается скриптом |
| Маленькие PR | проще ревью, меньше конфликтов |
| Независимое ревью | рекомендуется; требования к merge — по `AGENTS.md` §7 |
| Воспроизводимость | commit, config, seed, data version, MLflow run |
| Большое — вне git | данные, модели, предсказания, логи |

---

## 3. Роли

Для команды 2–5 человек роли могут совмещаться; автор не аппрувит свой PR.

| Роль | Ответственность |
|---|---|
| **Owner** | автор гипотезы/эксперимента; ведёт `meta.yaml`, `results/`, статус гипотезы |
| **Reviewer** | проверяет код, метрику, отсутствие утечек, воспроизводимость |
| **Runner** | уполномочен отправлять cluster job; следит за идемпотентностью |
| **Maintainer** | `main`, CI, зависимости, `src/`, `scripts/`, разрешение конфликтов |

Правила:
- Runner не запускает job без `job.yaml` и `meta.yaml`.
- Maintainer не «правит на лету» чужие эксперименты.

---

## 4. Типы работ

| Тип | Когда | Ветка | Артефакты |
|---|---|---|---|
| Гипотеза | есть идея, нет запуска | `hyp/H-...-slug` | `hypotheses/H-...md` |
| Эксперимент | проверяем гипотезу | `exp/E-...-slug` | `experiments/E-.../` |
| Общий код | фича/рефакторинг для всех | `feat/slug` | `src/`, `scripts/` |
| Багфикс | сломалось | `fix/slug` | минимальные изменения |
| Документация | процесс, отчёты | `docs/slug` | `docs/`, `hack_docs/` |
| Инфраструктура | CI, зависимости, окружение | `chore/slug` | `.github/`, `pyproject.toml`, `uv.lock` |

Если в эксперименте появилась переиспользуемая логика:
1. вынеси её отдельным `feat/` PR;
2. после merge перебазируй эксперимент;
3. не тащи общий рефакторинг внутри `exp/`.

---

## 5. Ветки

### 5.1. Именование

```text
exp/<E-ID>-<slug>
hyp/<H-ID>-<slug>
feat/<slug>
fix/<slug>
docs/<slug>
chore/<slug>
```

Примеры:

```text
exp/E-20261113-hist-cosine-a1
hyp/H-20261113-history-cosine
feat/shared-feature-store
fix/metric-tie-break
docs/mlflow-setup
chore/uv-lock-update
```

### 5.2. Правила

- ветка от свежего `main`;
- живёт **1–3 дня**;
- один владелец;
- перед PR — `git rebase origin/main`;
- после merge — удалить;
- не переиспользовать смердженную ветку;
- если ветка общая на двух агентов — только `merge`, не `rebase`.

---

## 6. Полный цикл работы

### Шаг 0. Синхронизация

```bash
git fetch --prune
git switch main
git pull --ff-only
# когда появится:
# make index
```

Прочитать:
- `AGENTS.md`;
- `docs/development-process.md`;
- `docs/mlflow.md`;
- `hypotheses/`, `experiments/`.

### Шаг 1. Проверить, нет ли дубля

```bash
ls hypotheses/
ls experiments/
grep -R "history cosine" hypotheses/ experiments/ 2>/dev/null
```

Если похожая гипотеза уже есть — не создавай новую, обнови существующую или свяжи свою.

### Шаг 2. Создать гипотезу

```bash
# когда появится скрипт:
# python scripts/new_hypothesis.py --title "History cosine features" --owner <ник>

# пока скрипта нет — вручную:
cp docs/templates/hypothesis.md hypotheses/H-20261113-history-cosine.md
```

Заполнить:
- `success_criteria` — **до запуска**;
- `Method` — как проверяем;
- `Risks` — утечки, стоимость, ограничения.

### Шаг 3. Создать эксперимент

```bash
# когда появится скрипт:
# python scripts/new_experiment.py --hypothesis H-... --title "..." --owner <ник>

# пока скрипта нет — вручную:
mkdir -p experiments/E-20261113-hist-cosine-a1/{code,results}
cp docs/templates/experiment-meta.yaml experiments/E-.../meta.yaml
cp docs/templates/experiment-config.yaml experiments/E-.../config.yaml
cp docs/templates/experiment-job.yaml experiments/E-.../job.yaml
```

Заполнить `meta.yaml`:
- `hypothesis`;
- `owner`;
- `branch`;
- `git.base_commit`;
- `data.version`.

### Шаг 4. Ветка

```bash
git switch -c exp/E-20261113-hist-cosine-a1
```

### Шаг 5. Реализация

- код — в `experiments/E-.../code/`;
- общие функции — в `src/` (отдельным PR);
- параметры — в `config.yaml`;
- запуск — в `job.yaml`;
- не хардкодить пути: `AVITO_DATA_DIR`;
- не логировать секреты.

### Шаг 6. Локальный smoke-тест

- 100–1000 лент;
- проверить, что метрика считается;
- проверить, что сабмит валиден;
- зафиксировать время и память.

### Шаг 7. Валидация

```bash
# когда появится:
# make validate
```

Пока вручную:
- ID уникальны;
- frontmatter заполнен;
- ссылки `H-...`/`E-...` существуют;
- нет больших файлов;
- нет секретов;
- `metrics.json` — числа.

### Шаг 8. Коммит и PR

```bash
git add hypotheses experiments
git commit -m "exp(E-20261113-hist-cosine-a1): add history cosine features"
git push -u origin HEAD
```

PR:
- заголовок по формату;
- описание по шаблону;
- draft, пока эксперимент не завершён;
- ссылка на гипотезу и MLflow run.

### Шаг 9. Ревью (рекомендуется)

Reviewer проверяет:
- корректность метрики;
- отсутствие утечек (`target`, val/test-статистика, `pos`);
- валидацию на полном val;
- воспроизводимость (seed, commit, data version);
- артефакты не в git;
- обновлены ли `meta.yaml`, `results/`, гипотеза.

### Шаг 10. Запуск на кластере

- Runner проверяет `job.yaml`;
- проверяет `cluster.job_id == null`;
- запускает job;
- записывает `job_id`, `status: running`.

### Шаг 11. Результаты

- job пишет в storage;
- `sync_results.py` забирает `metrics.json` и логи;
- Owner заполняет `results/analysis.md`;
- Owner обновляет `meta.yaml` и статус гипотезы;
- Owner добавляет ссылку на MLflow run.

### Шаг 12. Финальный PR и merge

- PR переведён из draft в ready;
- CI зелёный;
- требования защиты ветки на GitHub соблюдены;
- squash merge;
- ветка удалена;
- `main` обновлён.

---

## 7. Гипотезы

### 7.1. Файл

```text
hypotheses/H-<YYYYMMDD>-<slug>.md
```

Пример: `hypotheses/H-20261113-history-cosine.md`.

### 7.2. Frontmatter

```yaml
---
id: H-20261113-history-cosine
title: History cosine features improve NDCG
status: proposed
owner: k0luchiy
created: 2026-11-13
updated: 2026-11-13
tags: [features, history, catboost]
experiments: []
success_criteria:
  val_ndcg_delta: ">= +0.005 vs B0"
  public_ndcg_delta: ">= +0.003"
---
```

### 7.3. Статусы

```text
proposed → running → supported | refuted | inconclusive → archived
```

| Статус | Значение |
|---|---|
| `proposed` | идея описана, запусков нет |
| `running` | есть активный эксперимент |
| `supported` | критерии достигнуты |
| `refuted` | критерии не достигнуты |
| `inconclusive` | результат неоднозначен |
| `archived` | гипотеза закрыта/устарела |

### 7.4. Правила

- один файл = одна гипотеза;
- success criteria — до запуска;
- не редактируй чужую гипотезу;
- при завершении обнови `experiments`, `Results`, `Decision`;
- если гипотеза разбилась на несколько — создай новые и свяжи.

---

## 8. Эксперименты

### 8.1. Папка

```text
experiments/E-<YYYYMMDD>-<slug>-<suffix>/
```

Пример: `experiments/E-20261113-hist-cosine-a1/`.

### 8.2. Состав

```text
E-.../
├── meta.yaml
├── config.yaml
├── job.yaml
├── README.md
├── code/
│   └── train.py
└── results/
    ├── metrics.json
    └── analysis.md
```

### 8.3. Статусы

```text
draft → queued → running → succeeded | failed → analyzed → archived
```

| Статус | Значение |
|---|---|
| `draft` | конфиг/код готовятся |
| `queued` | job описан, ждёт отправки |
| `running` | job выполняется |
| `succeeded` | job завершён успешно |
| `failed` | job упал (результат сохраняется) |
| `analyzed` | результаты разобраны, вывод записан |
| `archived` | эксперимент закрыт |

### 8.4. Правила

- один эксперимент = один конфиг + один seed;
- изменение конфига после запуска = новый эксперимент;
- `failed` не удаляют;
- `meta.yaml` — только владелец;
- большие артефакты — в storage;
- `metrics.json` и `analysis.md` — в git.

---

## 9. PR и ревью

### 9.1. Размер

- один PR — одна логическая задача;
- общие изменения (`src/`, `scripts/`, зависимости) — отдельно;
- если PR > ~400 строк — подумай, не разбить ли.

### 9.2. Заголовок

```text
exp(E-...): ...
hyp(H-...): ...
feat: ...
fix(scope): ...
docs: ...
chore: ...
```

### 9.3. Описание

Шаблон: `.github/pull_request_template.md`.

Обязательно:
- что изменено и зачем;
- ссылка на гипотезу;
- ID эксперимента;
- как проверено;
- результаты (таблица);
- где артефакты;
- чек-лист.

### 9.4. Ревью

Reviewer проверяет:

- [ ] метрика совпадает с эталонной;
- [ ] нет `target` в признаках;
- [ ] `pos` не используется на val/test;
- [ ] нет статистик по val/test;
- [ ] валидация на полном val;
- [ ] seed и commit зафиксированы;
- [ ] данные не в git;
- [ ] артефакты в storage;
- [ ] MLflow run существует;
- [ ] `meta.yaml` и гипотеза обновлены;
- [ ] нет секретов;
- [ ] код читаем и воспроизводим.

### 9.5. Merge

- squash;
- заголовок = сообщение коммита;
- ветку удалить;
- после merge — `git switch main && git pull --ff-only`.

---

## 10. Merge и конфликты

### 10.1. Базовое правило

```bash
git fetch origin
git rebase origin/main
```

Не `merge main` в свою ветку, если ветка не общая.

### 10.2. Типы конфликтов

| Файл | Действие |
|---|---|
| Свой `meta.yaml`/`results/` | решай сам |
| Чужой `meta.yaml` | согласуй с владельцем |
| `reports/` (сгенерирован) | не разрешай, перегенерируй |
| `src/`, `scripts/` | координация с maintainer |
| `pyproject.toml`, `uv.lock` | один владелец, пересобрать lock |
| `AGENTS.md`, `docs/` | координация с maintainer |

### 10.3. Зависимости

- обновление зависимостей — отдельный `chore/` PR;
- после merge — `uv lock` и коммит `uv.lock`;
- не меняй зависимости внутри эксперимента.

---

## 11. Кластер

### 11.1. Декларация

`experiments/E-.../job.yaml`:

```yaml
experiment: E-20261113-hist-cosine-a1
backend: slurm            # slurm | kubernetes | other
image: registry.example/avito-mlcup:2026-11-13
command: >
  python experiments/E-20261113-hist-cosine-a1/code/train.py
  --config experiments/E-20261113-hist-cosine-a1/config.yaml
resources:
  gpu: 1
  cpu: 8
  ram_gb: 32
  time: "04:00:00"
env:
  AVITO_DATA_DIR: /mnt/data/avito-mlcup-2026
  MLFLOW_TRACKING_URI: https://mlflow.example.com
outputs:
  - s3://bucket/avito-mlcup2026/experiments/E-20261113-hist-cosine-a1/
```

### 11.2. Отправка

- только Runner или `scripts/submit_job.py`;
- проверка `cluster.job_id == null`;
- idempotency key = `E-ID`;
- job name = `E-ID`;
- после отправки — `status: running`, `job_id`, `submitted_at`.

### 11.3. Результаты

- job пишет **в storage**, не в git;
- `metrics.json` — маленький, синхронизируется в git;
- `train.log` — в MLflow artifact и/или storage;
- модель — в storage + `mlflow.log_model`.

### 11.4. Логи

- cluster logs — для отладки;
- `train.log` — артефакт запуска;
- MLflow не перехватывает stdout автоматически.

---

## 12. MLflow

Кратко; подробно — `mlflow.md`.

- MLflow = телеметрия, не планировщик и не замена git.
- `meta.yaml` хранит `mlflow.run_id`.
- MLflow run хранит теги `experiment_id`, `hypothesis_id`, `git_commit`.
- Агенты читают результаты через `mlflow.search_runs`, а не только через UI.
- Большие артефакты — в S3/MinIO, не в Postgres.

---

## 13. Артефакты и данные

### 13.1. Что в git

- код;
- конфиги;
- документация;
- `metrics.json`;
- `analysis.md`;
- маленькие графики (< 2 МБ).

### 13.2. Что не в git

- `competition/`, `*.zip`;
- `sample_submission.parquet`;
- `*.cbm`, `*.pt`, `*.onnx`;
- `*.memmap`;
- предсказания;
- `mlruns/`;
- `reports/`;
- `artifacts/`;
- `submissions/`;
- логи;
- секреты.

### 13.3. Storage

- `s3://bucket/avito-mlcup2026/experiments/<E-ID>/`;
- в `meta.yaml`: `uri`, `sha256`, `size`;
- модель — `mlflow.model_uri`.

### 13.4. Данные

- `AVITO_DATA_DIR`;
- `dataset_version = avito-mlcup-2026-2026-10-28`;
- не считать статистики по val/test;
- после конкурса удалить.

---

## 14. Отчёты и синхронизация

### 14.1. Генерируемые отчёты

`reports/` собирается скриптом `build_index.py` (когда появится):

- `INDEX.md` — все гипотезы и эксперименты;
- `leaderboard.md` — лучшие run’ы по метрикам;
- `registry.csv` — машиночитаемая таблица.

Правила:
- руками не редактировать;
- в git не коммитить (или коммитить только ботом);
- после pull — перегенерировать.

### 14.2. Ежедневная синхронизация

```bash
git fetch --prune
git switch main
git pull --ff-only
# make index
```

### 14.3. Еженедельный обзор

- какие гипотезы `supported`/`refuted`;
- какие эксперименты `failed` и почему;
- что идёт в финальное решение;
- какие ветки пора закрыть.

---

## 15. Коммуникация

- Вопросы по задаче — в чат команды/соревнования.
- Вопросы по процессу — issue/PR, не в личку.
- Перед крупной работой — короткий анонс в чате: «беру H-..., ветка exp/...».
- Draft PR — способ заявить о работе.
- Конфликт интересов/файлов — решать в PR, не в личке.

---

## 16. Комплаенс конкурса

- решение — собственная разработка;
- сторонний код — под коммерчески совместимой лицензией;
- не раскрывать решение публично до финальной стадии (09.12.2026 12:00 MSK);
- не публиковать данные и секреты;
- после конкурса удалить данные (п. 10.4 регламента).

---

## 17. Антипаттерны

| Антипаттерн | Почему плохо |
|---|---|
| Личная долгоживущая ветка | расходится с main, болезненный merge |
| Общий `experiments.csv` | конфликт на каждом PR |
| Коммит данных/моделей | репозиторий раздувается |
| Прямой push в main | нестабильный main |
| Агент мерджит свой PR | нет контроля |
| Job пишет в git-дерево | гонки и мусор |
| Несколько агентов в одной ветке | rebase ломает историю |
| Результаты только в чате | невоспроизводимо |
| Нет success criteria | пост-хок подгонка |
| Нет MLflow run | нельзя сравнить |
| Секреты в git | утечка |
| `reports/` руками | конфликты и устаревание |

---

## 18. FAQ

**Можно ли работать в одной ветке двум агентам?**
Нежелательно. Если нужно — только `merge`, не `rebase`, и один owner.

**Можно ли пушить в main?**
Нет. Только PR.

**Где хранить модель?**
В S3/MinIO + MLflow artifact; в git — только `model_uri`.

**Что делать, если эксперимент упал?**
`status: failed`, сохранить лог, описать причину в `analysis.md`, не удалять.

**Что делать, если гипотеза не подтвердилась?**
`status: refuted`, зафиксировать вывод и решение, эксперимент — `archived`.

**Нужен ли MLflow для каждого запуска?**
Да, для любого обучения, результаты которого используются в решении.

**Можно ли менять чужой `meta.yaml`?**
Нет. Только владелец или по согласованию.

**Куда писать длинные логи?**
В `train.log` → artifact; в git — только ссылка.

**Как понять, что уже сделано?**
`make index` → `reports/INDEX.md`; или `ls experiments/`.

**Кто решает, что идёт в финальное решение?**
Команда на еженедельном обзоре; фиксируется в `Decision` гипотезы и в `meta.yaml`.
