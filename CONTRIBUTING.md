# CONTRIBUTING.md

Краткое руководство для людей. Для AI-агентов обязателен `AGENTS.md`; устройство проекта — `docs/architecture.md`.

---

## 1. Что это за репозиторий

Командная работа над **Avito ML Cup 2026 «Персональное ранжирование»**: отсортировать готовых кандидатов
внутри каждой ленты, метрика — NDCG по лентам.

- `HYPOTHESES.md` — все гипотезы: что проверено, с каким результатом и ссылкой на эксперимент.
- `configs/` — эксперименты: папка `E-<дата>-<slug>/` с `README.md` (гипотеза, результаты, решение) и `config.py`.
- `src/avito_rank/` — вся логика: загрузка данных, признаки, модели, лоссы, метрика, хуки, обучение, сабмит, MLflow.
- `tools/` — команды для запуска.
- `tests/` — тесты.
- `docs/`, `hack_docs/`, `research/` — документация, материалы хакатона, исследование.

---

## 2. Первый запуск

```bash
git clone git@github.com:k0luchiy/AvitoMLHack.git
cd AvitoMLHack
uv sync --extra dev                 # окружение (Python 3.12, uv); --extra nn — torch, --extra mlflow — MLflow
uv run pytest
```

На кластере тяжёлые команды запускайте через `srun` или `sbatch`, а не напрямую на узле входа.
Подготовка окружения, флаги ресурсов и примеры: [работа со Slurm](docs/slurm.md).

Данные (19,25 ГБ архив, ~21 ГБ распакованных; см. `hack_materials/dataset/README.md`):

```bash
# положить распакованный competition/ рядом с репозиторием — или указать путь явно:
export AVITO_DATA_DIR=/path/to/competition
export AVITO_WORK_DIR=/path/to/work     # кэш признаков, запуски, сабмиты (по умолчанию ../work)
```

Кэш признаков (один раз на версию и сплит в рабочей папке; на кластере узлы могут читать общий кэш).
Сборка train долгая и требует места — начните с части шардов:

```bash
uv run python tools/build_features.py --split val
uv run python tools/build_features.py --split test
uv run python tools/build_features.py --split train --max-files 40 --workers 8
```

---

## 3. Как работать

1. Синхронизируйтесь и создайте ветку:
   ```bash
   git fetch --prune && git switch main && git pull --ff-only
   git switch -c exp/E-20261114-my-idea
   ```
2. Посмотрите `HYPOTHESES.md`: нет ли уже такой гипотезы. Новую добавьте разделом `## H-NNN — название`
   в конец файла (поля «Почему», «Ожидание», «Цена»).
3. Создайте эксперимент для гипотезы от того, с чем сравниваете:
   ```bash
   uv run python tools/new_experiment.py my-idea --hypothesis H-NNN --owner <ник> --base E-20261113-lgb-hist-v1
   ```
   **До запуска** заполните в `README.md`, что меняется и критерий успеха; в `config.py` — только отличия.
4. Смоук, затем настоящий запуск:
   ```bash
   uv run python tools/train.py configs/E-.../config.py --set data.train_files=3 model.num_boost_round=200
   uv run python tools/train.py configs/E-.../config.py
   ```
   Таблица результатов (val NDCG, сравнение с baseline с доверительным интервалом, срезы) появится в README сама,
   строка гипотезы в `HYPOTHESES.md` обновится тоже.
5. Напишите «Выводы и решение», обновите `status`/`decision` во frontmatter и запустите
   `uv run python tools/hypotheses.py` — статус гипотезы пересчитается.
6. Нужен сабмит — `uv run python tools/predict.py configs/E-.../config.py` (файл проверяется автоматически).
   Если загрузили на платформу — впишите `public_ndcg` во frontmatter.
7. `git rebase origin/main`, `uv run pytest`, PR по шаблону. Соблюдайте требования защиты ветки на GitHub;
   merge — squash, после него удалите ветку.

Изменения общего кода (`src/`, `tools/`, `configs/_base_/`, зависимости) — отдельным `feat/`/`chore/` PR.

---

## 4. Правила, которые нельзя нарушать

- Никаких прямых пушей в `main`; одна задача — одна короткая ветка.
- Не коммитить данные, кэш, модели, сабмиты, логи, секреты.
- Эксперимент — это конфиг: код не копируется в папку эксперимента.
- Не редактировать чужие эксперименты и автоматический блок результатов.
- Каждый эксперимент проверяет гипотезу из `HYPOTHESES.md`; критерий успеха — до запуска; решения — по val, не по public.
- Таблицу в `HYPOTHESES.md` и блок результатов в README руками не править — их генерируют инструменты.
- Никаких утечек: `target`, `pos` на val/test, ID как признаки, статистики по val/test (подробно — `AGENTS.md` §8).
- Изменили код признака — новая версия признаков.
- Сабмиты: 5 в день **на всю команду** — договаривайтесь в чате, кто и что отправляет.
- Не раскрывать решение публично до финальной стадии конкурса (09.12.2026 12:00 MSK).

---

## 5. MLflow

Работает и без сервера: все результаты лежат в `$AVITO_WORK_DIR/runs/`. Когда сервер есть:

```bash
uv sync --extra mlflow
export MLFLOW_TRACKING_URI=https://...  MLFLOW_TRACKING_USERNAME=...  MLFLOW_TRACKING_PASSWORD=...
uv run python tools/mlflow_sync.py      # дослать запуски, сделанные без сервера
```

---

## 6. Документация

| Документ | О чём |
|---|---|
| `AGENTS.md` | контракт для AI-агентов (и полный свод правил) |
| `HYPOTHESES.md` | гипотезы, статусы, результаты экспериментов |
| `docs/architecture.md` | устройство проекта, как добавить признак/модель/эксперимент, MLflow, факты о данных |
| `configs/README.md` | правила папки экспериментов |
| `docs/slurm.md` | локальный запуск и Slurm: `srun`, `sbatch`, ресурсы и логи |
| `docs/mlflow.md` | соглашения MLflow и развёртывание сервера |
| `docs/development-process.md` | прежняя версия процесса (частично устарела; при расхождении действует `AGENTS.md`) |
| `hack_docs/` | хакатон: правила, данные, метрика, бейзлайны |
| `research/` | исследование RecSys Авито |

---

## 7. Вопросы

- Чат команды — в вашем мессенджере.
- Чат соревнования — https://t.me/+3bJmHVSkojJkNGJi.
- Проблемы процесса — в issue/PR, не в личку.
