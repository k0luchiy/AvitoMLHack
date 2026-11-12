# 10. Источники, локальные копии и целостность

**Дата сбора:** 12 ноября 2026.
**Все времена:** MSK, если не указано иное.

---

## 10.1. Официальные страницы

| Ресурс | URL |
|---|---|
| Соревнование | https://ods.ai/competitions/avitotechrecsys2026 |
| FAQ | https://ods.ai/competitions/avitotechrecsys2026/faq |
| Данные | https://ods.ai/competitions/avitotechrecsys2026/dataset |
| Лидерборд | https://ods.ai/competitions/avitotechrecsys2026/leaderboard |
| Хаб Авито | https://ods.ai/hubs/avitotech |
| Чат соревнования | https://t.me/+3bJmHVSkojJkNGJi |
| Канал DS-инженеров Авито | https://t.me/+fUPXRtnIx8w5YzUy |
| Канал разработчика | https://t.me/ml_bu |
| Поддержка ODS | support@datasouls.com |

---

## 10.2. Файлы и прямые ссылки

| Файл | URL | Размер | Локально |
|---|---|---:|---|
| Регламент PDF | https://storage.yandexcloud.net/ds-ods/files/data/docs/competitions/AvitoTechMLCup_2026_Recsys/Rules_Avito_tech_ML_cup_2026.pdf | 150 КБ | `hack_materials/rules/` |
| Полный датасет | https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip | 19,25 ГБ | **не скачан** |
| Бейзлайны | https://storage.yandexcloud.net/avitotech-mlcup-2026/baseline.zip | 37,2 КБ | `hack_materials/baselines/` |
| Шаблон сабмита | https://storage.yandexcloud.net/avitotech-mlcup-2026/sample_submission.parquet | 16,8 МБ | `hack_materials/sample_submission/` |
| Бейзлайны на Яндекс.Диске | https://disk.yandex.ru/d/-yiHFTmh4VIAIQ | — | продублированы в `baseline.zip` |

---

## 10.3. Локальные снимки страниц

| Файл | Что это | Размер |
|---|---|---:|
| `hack_docs/raw/competition.html` | HTML страницы соревнования | 157 КБ |
| `hack_docs/raw/faq.html` | HTML FAQ | 144 КБ |
| `hack_docs/raw/dataset.html` | HTML страницы данных | 181 КБ |
| `hack_docs/raw/leaderboard.html` | HTML лидерборда (снимок) | 202 КБ |
| `hack_docs/raw/rules_raw.txt` | текст регламента, извлечён `pdftotext` | 44 КБ |
| `hack_docs/raw/SHA256SUMS.txt` | контрольные суммы скачанных файлов | <1 КБ |

Снимки — «как было на 12.11.2026». Живые страницы могли измениться.

---

## 10.4. Скачанные материалы и SHA256

```
a5701062e0ca817309887f1f4fbc29fa1ffeaa562228baeaf33e33b2e7302b8d  Rules_Avito_tech_ML_cup_2026.pdf
0bcbed69e4aefb169f05d7dbec080c42c181ec5b587227c64219465b8edde309  baseline.zip
7837aabc8084c244c30c3da6ed28fdd666fda5ea6ae19075c00bb4204de7b53c  sample_submission.parquet
ff1520b4dcc99b130d6ff1e06486d1b9ecce36548e63ee9e637165fa3c12e2a1  readme_from_archive.md
```

Проверка:
```bash
cd hack_materials
sha256sum -c ../hack_docs/raw/SHA256SUMS.txt
```
(пути в файле указаны относительно `hack_materials/`; при необходимости поправить префиксы).

---

## 10.5. Метаданные датасета

| Часть | `data.meta` |
|---|---|
| train | `{"dtype":"int8","shape":[81557944,128],"order":"C"}` |
| val | `{"dtype":"int8","shape":[2516711,128],"order":"C"}` |
| test | `{"dtype":"int8","shape":[4710948,128],"order":"C"}` |

Локально: `hack_materials/dataset/{train,val,test}_data.meta.json`.

---

## 10.6. Что НЕ скачано и почему

| Ресурс | Причина |
|---|---|
| `competition.zip` (19,25 ГБ) | на диске было ~2,2 ГБ свободно |
| Распакованный датасет | требует ещё ~20–40 ГБ |
| `test_answers.parquet` | не публикуется; используется только организаторами |

Инструкция по скачиванию полного датасета: `hack_materials/dataset/README.md`.
Скрипт: `hack_materials/dataset/download_dataset.sh`.

---

## 10.7. Как извлечены README и meta без полной загрузки

Архив поддерживает HTTP range-запросы. Через `remotezip` прочитаны только нужные записи:

```python
from remotezip import RemoteZip
url = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"
with RemoteZip(url) as z:
    print(z.namelist()[:10])
    open("readme_from_archive.md", "wb").write(z.read("competition/readme.md"))
    for split in ("train", "val", "test"):
        data = z.read(f"competition/{split}/item_embeddings/data.meta")
        open(f"{split}_data.meta.json", "wb").write(data)
```

Это дало точные цифры по лентам, parquet-файлам и строкам эмбеддингов без скачивания 19,25 ГБ.

---

## 10.8. Сводная карта документов

| Документ | Что внутри |
|---|---|
| `README.md` | быстрые факты, навигация |
| `01_overview.md` | обзор, организаторы, каналы, статус |
| `02_rules.md` | регламент по пунктам |
| `03_timeline.md` | даты и дедлайны |
| `04_dataset.md` | структура, схема, размеры, чтение, скачивание |
| `05_metric_and_leaderboard.md` | метрика, оценщик, лидерборд |
| `06_submission.md` | формат и правила сабмита |
| `07_baselines.md` | CatBoost, Transformer, метрика |
| `08_faq.md` | FAQ и трактовка |
| `09_checklist.md` | чек-лист |
| `10_sources.md` | этот файл |

---

## 10.9. Полезные внешние материалы по задаче

- Research-досье по рекомендательным системам Авито: `../research/README.md`.
- Playbook под ранжирование: `../research/09_playbook_ranking_task.md`.
- Публичные решения и репозитории: `../research/08_public_solutions.md`.
