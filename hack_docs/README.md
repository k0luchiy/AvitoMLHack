# Avito ML Cup 2026 — документация хакатона

**Снимок состояния:** 12 ноября 2026.
**Соревнование:** «Персональное ранжирование | Avito ML cup 2026»
**Платформа:** ODS.ai — https://ods.ai/competitions/avitotechrecsys2026

Здесь собраны регламент, сроки, описание данных, метрика, формат сабмита, разбор бейзлайнов, FAQ и практический чек-лист. Скачанные материалы — в `../hack_materials/`.

---

## Быстрые факты

| Параметр | Значение |
|---|---|
| Старт | 28 октября 2026, 12:00 MSK |
| Конец приёма решений | 8 декабря 2026, 23:59 MSK |
| Выбор финального решения | 9 декабря 2026, 00:00–12:00 MSK |
| Определение победителей | 9–14 декабря 2026 |
| Уведомление победителей | 15–25 декабря 2026 |
| Выплата призов | до 31 декабря 2026 |
| Призовой фонд | 1 500 000 ₽ после НДФЛ (2 301 230,77 ₽ до НДФЛ) |
| Призы | 750 000 / 450 000 / 300 000 ₽ после НДФЛ |
| Команды | до 4 человек; объединение — до 8 декабря |
| Сабмиты | 5 в день на команду (не переносятся) |
| Метрика | NDCG (бинарные гейны, равный вес лент) |
| Public / Private | ~30% / ~70% теста по времени |
| Участники (12.11.2026) | 1 195 |
| Команды (12.11.2026) | 434 |
| Сабмиты (12.11.2026) | 5 266 |
| Лидер (12.11.2026) | 0.39377 NDCG |
| Бейзлайн (воспроизведение участником) | ~0.346 NDCG (public) |

---

## Что в этой папке

| Файл | Содержание |
|---|---|
| `README.md` | этот файл: быстрые факты и навигация |
| `01_overview.md` | обзор соревнования, организаторы, каналы, статус |
| `02_rules.md` | полный разбор регламента (12 страниц PDF) |
| `03_timeline.md` | все даты и дедлайны по московскому времени |
| `04_dataset.md` | структура архива, схема, размеры, правила сборки, чтение данных |
| `05_metric_and_leaderboard.md` | метрика, эталонный расчёт, public/private, лидерборд |
| `06_submission.md` | формат сабмита, требования, лимиты, финальный выбор |
| `07_baselines.md` | CatBoost и Transformer: архитектура, конфиги, CLI, зависимости |
| `08_faq.md` | FAQ платформы + трактовка + найденные неточности |
| `09_checklist.md` | чек-лист участия, данных, модели, сабмита, топ-10 |
| `10_sources.md` | все ссылки, локальные снимки, SHA256, что не скачано |
| `raw/` | офлайн-снимки страниц ODS и текст регламента |

---

## Что в `../hack_materials`

| Путь | Содержимое | Размер |
|---|---|---|
| `rules/Rules_Avito_tech_ML_cup_2026.pdf` | официальный регламент, 12 страниц | 150 КБ |
| `baselines/baseline.zip` | официальный архив бейзлайнов | 37 КБ |
| `baselines/extracted/` | распакованные скрипты, README, `pyproject.toml`, `uv.lock` | ~90 КБ |
| `sample_submission/sample_submission.parquet` | шаблон сабмита на весь test | 16.8 МБ |
| `dataset/readme_from_archive.md` | README из `competition.zip`, извлечён range-запросами | 12 КБ |
| `dataset/{train,val,test}_data.meta.json` | метаданные memmap эмбеддингов | <1 КБ |
| `dataset/download_dataset.sh` | скрипт скачивания полного архива | — |
| `dataset/README.md` | инструкция по полному датасету | — |

**Полный `competition.zip` (19,25 ГБ) НЕ скачан:** на диске свободно ~2,2 ГБ. Подробности и команда для скачивания — в `../hack_materials/dataset/README.md`.

---

## С чего начать

1. Прочитать `02_rules.md` — особенно допуск, дедлайны и запрет раскрытия решения.
2. Прочитать `03_timeline.md` — зафиксировать даты.
3. Прочитать `04_dataset.md` — понять схему и ограничения.
4. Прочитать `07_baselines.md` — запустить CatBoost-бейзлайн.
5. Прочитать `09_checklist.md` — пройти по пунктам.

---

## Официальные ссылки

- Соревнование: https://ods.ai/competitions/avitotechrecsys2026
- FAQ: https://ods.ai/competitions/avitotechrecsys2026/faq
- Данные: https://ods.ai/competitions/avitotechrecsys2026/dataset
- Лидерборд: https://ods.ai/competitions/avitotechrecsys2026/leaderboard
- Хаб Авито: https://ods.ai/hubs/avitotech
- Чат соревнования: https://t.me/+3bJmHVSkojJkNGJi
- Канал DS-инженеров Авито: https://t.me/+fUPXRtnIx8w5YzUy
- Канал разработчика соревнования: https://t.me/ml_bu
- Регламент (PDF): https://storage.yandexcloud.net/ds-ods/files/data/docs/competitions/AvitoTechMLCup_2026_Recsys/Rules_Avito_tech_ML_cup_2026.pdf
- Полный датасет: https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip
- Бейзлайны: https://storage.yandexcloud.net/avitotech-mlcup-2026/baseline.zip
- Шаблон сабмита: https://storage.yandexcloud.net/avitotech-mlcup-2026/sample_submission.parquet
