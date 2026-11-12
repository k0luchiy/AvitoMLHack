# CONTRIBUTING.md

Краткое руководство для людей. Для AI-агентов обязателен `AGENTS.md`.

---

## 1. Что это за репозиторий

Командная работа над **Avito ML Cup 2026 «Персональное ранжирование»**.

- `hack_docs/` — регламент, данные, метрика, бейзлайны, чек-листы.
- `research/` — исследование рекомендательных систем Авито.
- `hack_materials/` — регламент, бейзлайны, скрипты, метаданные.
- `hypotheses/` — гипотезы.
- `experiments/` — эксперименты.
- `docs/` — процесс разработки, MLflow, шаблоны.

---

## 2. Первый запуск

```bash
git clone https://github.com/k0luchiy/AvitoMLHack.git
cd AvitoMLHack

# Python 3.11 + uv
cd hack_materials/baselines/extracted
uv sync --locked --no-config --default-index https://pypi.org/simple
source .venv/bin/activate
```

Данные:

```bash
cd ../../dataset
bash download_dataset.sh
export AVITO_DATA_DIR="$PWD/competition"
```

---

## 3. Как работать

1. Синхронизируйся:
   ```bash
   git fetch --prune
   git switch main
   git pull --ff-only
   ```
2. Создай ветку под задачу:
   ```bash
   git switch -c exp/E-20261113-my-idea-a1
   ```
3. Работай маленькими коммитами.
4. Перед PR:
   ```bash
   git fetch origin
   git rebase origin/main
   # make validate
   ```
5. Открой PR по шаблону.
6. После approve — squash merge, ветку удалить.

---

## 4. Правила, которые нельзя нарушать

- Никаких прямых пушей в `main`.
- Одна задача = одна короткая ветка.
- Не коммить данные, модели, предсказания, `mlruns/`, `reports/`, секреты.
- Не редактируй чужие гипотезы/эксперименты.
- У каждого эксперимента — `meta.yaml` и ссылка на гипотезу.
- У каждого запуска — MLflow run с тегами.
- Перед коммитом — валидация.
- Не раскрывай решение публично до финальной стадии конкурса.

---

## 5. Документация

| Документ | О чём |
|---|---|
| `AGENTS.md` | контракт для AI-агентов |
| `docs/development-process.md` | полный процесс разработки |
| `docs/mlflow.md` | MLflow: теги, метрики, артефакты, API |
| `docs/templates/` | шаблоны гипотез и экспериментов |
| `hack_docs/` | хакатон: правила, данные, метрика, бейзлайны |
| `research/` | исследование RecSys Авито |

---

## 6. Вопросы

- Чат команды — в вашем мессенджере.
- Чат соревнования — https://t.me/+3bJmHVSkojJkNGJi.
- Проблемы процесса — в issue/PR, не в личку.
