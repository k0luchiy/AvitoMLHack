# Полный датасет Avito ML Cup 2026

**Статус:** НЕ скачан. На диске было ~2,2 ГБ свободно, а архив занимает 19,25 ГБ.

---

## 1. Что скачивать

| Файл | URL | Размер |
|---|---|---:|
| `competition.zip` | https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip | **19 246 962 474 байт** |
| `sample_submission.parquet` | https://storage.yandexcloud.net/avitotech-mlcup-2026/sample_submission.parquet | 16,8 МБ |
| `baseline.zip` | https://storage.yandexcloud.net/avitotech-mlcup-2026/baseline.zip | 37,2 КБ |

`sample_submission.parquet` и `baseline.zip` уже лежат в соседних папках.

Метаданные архива:
- Last-Modified: 2026-10-28 07:09:19 UTC
- ETag: `"d3288eba5c8598d86d984dc211832c84-1836"`
- `Accept-Ranges: bytes`

---

## 2. Требования к диску

| Что | Объём |
|---|---:|
| `competition.zip` | 19,25 ГБ |
| Распакованный датасет | ориентировочно 20–40 ГБ |
| Рабочее пространство (фичи, модели, сабмиты) | 10–30 ГБ |
| **Минимум для скрипта** | **≥45 ГБ свободно** |
| **Рекомендуемый запас** | **≥60 ГБ свободно** |

Пик при скачивании и распаковке — около **38 ГиБ** (архив 17,9 ГиБ + распакованные данные 19,85 ГиБ). Скрипт по умолчанию удаляет архив после успешной распаковки.

Проверить:
```bash
df -h .
```

---

## 3. Скачивание

### Вариант A: скрипт

```bash
cd hack_materials/dataset
chmod +x download_dataset.sh
./download_dataset.sh
```

Скрипт проверяет свободное место, качает с поддержкой докачки (`curl -C -`), сверяет размер, распаковывает и по умолчанию удаляет архив.

Опции:
```bash
FORCE=1 ./download_dataset.sh      # игнорировать проверку свободного места
KEEP_ZIP=1 ./download_dataset.sh   # оставить competition.zip после распаковки
```

Если скачивание оборвалось — просто запустите скрипт ещё раз: он продолжит с места обрыва.

### Вариант B: вручную

```bash
cd hack_materials/dataset
curl -L --fail --retry 3 -o competition.zip \
  https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip

ls -l competition.zip
# ожидается 19 246 962 474 байт

unzip -q competition.zip -d competition
```

### Вариант C: докачка

`curl -C -` продолжит с места обрыва:
```bash
curl -L -C - -o competition.zip \
  https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip
```

---

## 4. Проверка

```bash
stat -c '%s' competition.zip
# 19246962474
```

Если размер меньше — скачивание не завершено.

---

## 5. Структура после распаковки

```text
competition/
├── readme.md
├── sample_submission.parquet
├── train/
│   ├── impressions/
│   │   ├── part-*.parquet   (512 файлов)
│   │   └── _SUCCESS
│   └── item_embeddings/
│       ├── data.memmap
│       └── data.meta
├── val/
│   ├── impressions/
│   │   ├── part-*.parquet   (64 файла)
│   │   └── _SUCCESS
│   └── item_embeddings/
│       ├── data.memmap
│       └── data.meta
└── test/
    ├── impressions/
    │   ├── part-*.parquet   (64 файла)
    │   └── _SUCCESS
    └── item_embeddings/
        ├── data.memmap
        └── data.meta
```

---

## 6. Точные размеры

| Часть | Лент | Parquet-файлов | Строк эмбеддингов |
|---|---:|---:|---:|
| train | 3 151 208 | 512 | 81 557 944 |
| val | 14 423 | 64 | 2 516 711 |
| test | 28 595 | 64 | 4 710 948 |

`data.meta`:

| Часть | dtype | shape | order |
|---|---|---|---|
| train | int8 | `[81557944, 128]` | C |
| val | int8 | `[2516711, 128]` | C |
| test | int8 | `[4710948, 128]` | C |

Локальные копии meta: `train_data.meta.json`, `val_data.meta.json`, `test_data.meta.json`.

---

## 7. Чтение без полной загрузки

Архив поддерживает range-запросы, поэтому README и meta можно читать удалённо:

```bash
pip install remotezip
python - <<'PY'
from remotezip import RemoteZip
url = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"
with RemoteZip(url) as z:
    print("entries:", len(z.namelist()))
    print(z.read("competition/readme.md").decode()[:2000])
PY
```

Так уже получены `readme_from_archive.md` и `*_data.meta.json` в этой папке.

**Но для обучения нужны сами Parquet-файлы** — их нужно скачать.

---

## 8. Что внутри `competition.zip`

- `competition/readme.md` — официальное описание датасета;
- `competition/sample_submission.parquet` — шаблон;
- `train/`, `val/`, `test/` — impression-файлы и memmap-эмбеддинги.

Правильные ответы test **не входят** в публичный архив.

---

## 9. После скачивания

```bash
# быстрая проверка чтения
python - <<'PY'
import polars as pl
df = pl.scan_parquet("competition/train/impressions/part-*.parquet").head(1).collect()
print(df.columns)
print(df.shape)
PY
```

Далее — `../../hack_docs/07_baselines.md` и `../../hack_docs/09_checklist.md`.

---

## 10. Важно

- Не индексировать `-1` в memmap.
- `int8 → float32` перед dot/cosine.
- Читать **все** `part-*.parquet`.
- Не считать статистики по val/test.
- После завершения конкурса данные удалить (п. 10.4 регламента).
