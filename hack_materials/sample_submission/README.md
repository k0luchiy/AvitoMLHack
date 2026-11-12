# sample_submission.parquet

Файл **не хранится в git**: это 16,8 МБ соревновательных данных, которые легко скачать заново.

Скачать:

```bash
cd hack_materials/sample_submission
curl -L --fail -o sample_submission.parquet \
  "https://storage.yandexcloud.net/avitotech-mlcup-2026/sample_submission.parquet"
```

Проверка:

```bash
stat -c '%s' sample_submission.parquet   # 16 787 425 байт
```

Ожидаемые характеристики: 2 904 806 строк, 28 595 лент, колонки `feed_id` (Int32), `item_id` (Int32), `score` (Float32), все `score = 0.0`.

Подробности — в `../../hack_docs/06_submission.md`.
