# Архитектурный бриф для проектирования нового Solo Transformer Ranker

> **Назначение документа:** единый самодостаточный технический справочник по задаче, физике данных, эволюции нейросетей (`NNRanker` -> `MonoTransformer` -> `FeedGraph v1/v2+` -> `DecoupledTransformer`), эмпирическому скорборду, мотивации принятых решений, анатомии ошибок и открытым гипотезам. Предназначен для проектирования новой **соло-архитектуры трансформера**, способной в одиночку превзойти как текущий граф (`FeedGraph 500k`: **0.38368**), так и бленд с GBDT (`blend-top3 + fg500k`: **0.38527** / `stage2`: **0.38626**), с устойчивым обобщением на холодный старт `test`.

---

## 1. Постановка задачи и физика данных (Hard Constraints)

### 1.1. Сплиты и масштаб
- **Метрика:** `NDCG@all` по ленте (`feed_id`). Валидация — `14,423` лент (`1,389,971` кандидатов, `65` шардов).
- **Train:** `513` шардов, `3.15M` лент (`06–19.09` MSK, `15–16.09` почти пустые):
  - **Позднее окно (`train_from="2026-09-17"`, `17–19.09`):** `758,764` лент (`24%` train). На этом окне обучаются модели с коллаборативными фичами (`item_stats_until="2026-09-15"`, `cf1` / `gd1` на пре-окне), чтобы соблюсти темпоральный holdout без утечек.
  - **Раннее окно (`train_until="2026-09-17"`, `06–16.09`):** `2,392,444` лент (~`2.39M`), используется для чисто контентного претрейна (`H-074`) без `cf1` и `item_stats`.
- **Val:** `22` и `24.09`, `14,423` лент, `1,389,971` кандидатов.
- **Test:** `26–29.09`, `28,595` лент, `2,904,806` строк (`2,381,673` уникальных `item_id`).

### 1.2. Экстремальный cold-start и правило индуктивности
- На `test` **`46.5%` айтемов** не встречались в train (`53.5%` item coverage); **`~70%` пользователей** не было в train (`30.3%` user coverage). На `val`: `65%` item coverage, `~33%` user coverage.
- В `0 / 14,423` лентах `val` какой-либо кандидат встречается внутри собственной истории `H` той же ленты.
- **Жёсткое правило (`AGENTS.md` §8):** ID-эмбеддинги (`item_id`, `user_id`) запрещены. Любая нейросеть должна быть полностью индуктивной — опираться на:
  - 128-мерные квантованные контентные эмбеддинги (`int8`, делятся на L2-норму -> единичная сфера FP32), отдельно для `user_embedding`, кандидатов `C` и событий истории `H` (с флагом пропуска `c_missing` / `h_missing`);
  - дискретные метаданные: `category_id` (`54` валидных категории `0..53`, неизвестные `< 0`), а для истории — `h_type` (`event_type`), `h_source` (`event_source`) и позиция давности `0..255` (таймстемпов нет; список упорядочен от самых новых к старым, индекс `0` — самое свежее событие);
  - плотные скаляры кандидата `f1..f5`, где **`f1–f3` — свойства пары `(user, item)`** (нельзя переносить при смешивании с чужими негативами!), а **`f4–f5` — свойства айтема**;
  - темпорально изолированные коллаборативные фичи (`MONO_TABULAR_COLUMNS`: 14 колонок `it_*` и `cf_*`, опционально `GD1_COLUMNS`: 10 диффузионных фич).

### 1.3. Структурные сдвиги `train -> val -> test`
1. **Порядок кандидатов в ленте:** на `train` кандидаты отсортированы продовым ранжировщиком (`~6%` CTR на позициях `0–9` против `~1%` ниже); на `val` и `test` списки кандидатов **случайно перемешаны**. Нельзя опираться на индекс кандидата в ленте.
2. **Усечение `event_type = 1` в истории:** на `train` история с `event_type == 1` обрезана до `200` (`27.8%` лент имеют `> 114`), тогда как на `val` и `test` кап составляет `~100–109` (`0.8% > 114`). В коде это компенсируется параметром `train_cap_t1 = 105` при чтении train (`src/avito_rank/nn/data.py`).
3. **Старение (aging) коллаборативных фич:** покрытие ненулевыми значениями `cf1` падает с **`28.4%`** (`17–19.09`) до **`21.0%`** (`val`) и **`18.1%`** (`test`); покрытие `item_stats` падает с **`65%`** (`val`) до **`54%`** (`test`). При проверке состаренного `item_stats` на val эффект H-003 уменьшался на `-0.0016` (`lgb-item-stats`).
4. **Очистка утечек в табличных входах:** прежняя фича `it_ctr_debiased` использовала глобальный `_position_base_rate` с конца train без фильтрации по дате — забанена на уровне whitelist `SAFE_TABULAR_COLUMNS` в [`src/avito_rank/nn/data.py`](../src/avito_rank/nn/data.py).
5. **Ловушка `bfloat16` при инференсе (ties bug):** на раннем `nn-history` инференс в `bf16` давал **`33.56%` ничьих** среди кандидатов (`4,621` лент с ничьей между позитивом и негативом). Для всех полноленточных архитектур (`mono_neuromorphic`, `feed_graph`, `decoupled`) в [`src/avito_rank/training/nn.py`](../src/avito_rank/training/nn.py) принудительно выставлено `eval_amp = False` (оценка и предикт строго в FP32), а парные косинусы, `PLE-16` и `SoftPairPooling` исполняются внутри `torch.autocast(..., enabled=False)`.

---

## 2. Эмпирический скорборд, анатомия ошибок и мотивация решений

### 2.1. Сводка ключевых экспериментов (val `NDCG@all`)

| Модель / Эксперимент | Семейство | Шаги / Бюджет | Val NDCG | Детали / Срезы / Вывод |
|---|---|---:|---:|---|
| `E-20261124-lgb-covis-full` | GBDT (LGBM) | — | **0.37939** | `101-300: 0.2772`, `history=0: 0.3761`, `n_pos=1: 0.3752`, `recall@30: 0.747` |
| `E-20261124-blend-top3` | GBDT-бленд | — | **0.37954** | `101-300: 0.2781`, `history=0: 0.3716`, `n_pos=1: 0.3754` |
| `E-20261125-stage2-top3-400` | GBDT-2stage | — | **0.38074** | `+0.00119` `[+0.00001, +0.00239]` к `blend-top3` |
| `E-20261125-tabm-listwise` | TabM MLP | — | 0.37507 | Spearman vs lgb `0.922` (mean) / `0.939` (median); бленд `0.37834` (`-0.00121`) — **отклонено** |
| `E-20261124-nn-listwise-full` | `NNRanker` (decoder) | — | 0.36186 | базовый сет-декодер без парного edge bias |
| `E-20261114-nn-history` | `NNRanker` + history | — | 0.36217 | Spearman vs top `0.865`; страдал от `33.56%` `bf16` ничьих |
| `E-20261125-mono-raw` | `MonoTransformer` | 5k | 0.36344 | `LayerNorm + GELU + 26 PLE`, без парных edge bias |
| `E-20261125-mono-astrocyte` | `Mono` + STM/Astro | 5k | 0.36316 | `+0.00014` к `mono-stm` (`0.36302`), ДИ пересекает `0` — **отклонено** |
| `E-20261127-mono-stm-30k` | `Mono` + `NeuromorphicSTM` | 30k | 0.36456 | ~`0.8 steps/s` (23× медленнее графа) — **удалено из кодовой базы** |
| `HistorySASRec` (`H-072`) | Next-item self-attn | 20k–40k | 0.35094 | plateau `0.35075` @25k; в GBDT `0.37579..0.37653` vs `0.37652` — **отклонено** |
| `Tournament top-30` (`H-066`) | отсечение в 2 этапа | — | 0.36764 | `-0.01191` к контрольному уровню — **отклонено** |
| `lgb-category-gap` (`H-059`) | GBDT + gapcat | — | 0.37897 | `-0.00042` в деревьях — в GBDT отброшен, в `PLE-16` нейросети оставлен |
| `E-20261125-nn-feed-graph` | `FeedGraph v1` | 6k | 0.34916 | кривая резко растёт на последних шагах |
| `E-20261125-nn-feed-graph-30k` | `FeedGraph v1` | 30k | 0.36925 | ~`7.5 steps/s` на GPU |
| `E-20261127-nn-feed-graph-100k` | `FeedGraph v1` | 100k | 0.37867 | `history=0: 0.3872`; Spearman `0.874` vs `blend-top3`; бленд `0.8/0.2` -> **0.38176** |
| `E-20261127-nn-feed-graph-200k` | `FeedGraph v1` | 200k | 0.38105 | обогнал GBDT `lgb-covis-full` и `blend-top3` соло |
| `E-20261127-nn-feed-graph-500k` | `FeedGraph v1` | 500k (best `@325k`, stop `450k`) | **0.38368** | `5-20: 0.5831`, `21-50: 0.4276`, `51-100: 0.3451`, **`101-300: 0.2781`** (`recall@30=0.404`, `miss@30=6190`), **`history=0: 0.3587`**, `1-63: 0.3951`, `64-255: 0.3858`, `256: 0.3759`, `n_pos=1: 0.3796` |
| `E-20261128-blend-top3-feedgraph500k` | Бленд `0.5/0.5` | — | **0.38527** | **`+0.00351` `[+0.00209, +0.00494]`** (сильная ортогональность графа и GBDT) |
| `E-20261128-stage2-blend-fg500k` | Stage-2 поверх бленда | `@60` | **0.38626** | `+0.00099` `[-0.00004, +0.00190]` (inconclusive) |

### 2.2. Анатомия потерь на валидации
По диагностике ранжирования (из отчёта анализа ошибок):
- **`36.8%` позитивов** находятся за пределами `top-30` (цена потери recall на длинных лентах).
- Около **`62.5%` потерь со стороны позитивов** сосредоточено **внутри `top-30`** (точная перестановка наверху и разрыв между лучшими кандидатами).
- Ленты с единственным позитивом **`n_pos = 1` дают `74.9%` всей потери NDCG** по валидации (`fg500k` на `n_pos=1`: `0.3796` vs `blend-top3`: `0.3754`).
- Критический срез `fg500k`: при росте с `100k` до `500k` общий скор вырос с `0.37867` до `0.38368`, но срез **`history = 0` рухнул с `0.3872` до `0.3587`** (ниже даже `lgb-covis-full` `0.3761`!), а на длинных лентах `101-300` граф набрал только **`0.2781`** (на уровне `blend-top3`, `recall@30=0.404` / `miss@30=6190`), сильно уступая коротким `5-20` (`0.5831`) и `21-50` (`0.4276`).

### 2.3. Семь решений «почему так, а не иначе»

1. **Почему отказались от «ванильного» `MonoTransformerRanker` и `NeuromorphicSTM`/астроцита:**
   - Обычный self-attention в `MonoTransformerRanker` получает косинус `(C, H)` и совпадение категорий только как **неявную геометрию 128d-эмбеддингов, сложенных в `width` с метаданными**, без прямого парного edge-bias в логитах внимания. За разумный бюджет он выучивал парное сходство слабо (`0.36344`).
   - Внешний `NeuromorphicSTM` + астроцит добавлял медленную рекуррентную память (`~0.8 steps/s` — **в ~23× медленнее** `FeedGraph`), не дал статзначимого выигрыша (`0.36316` на 5k, `+0.00014`; `0.36456` на 30k), и был полностью удалён из репозитория (`neuromorphic.py`).
2. **Почему `FeedGraphRanker` (`[U | H | C | Cat]`) стал основной архитектурой:**
   - Он **уже является моно-трансформером**, но с правильным структурным индуктивным байесом: прямым добавлением `bias_cos * cos(i, j)` и `bias_cat * same_cat(i, j)` в логиты внимания, жёстким запретом утечки `C -> U/H` и `Cat -> U`, плюс промежуточными хабами `CATEGORY` (`0..53`).
   - В отличие от `TabM` (Spearman `0.922/0.939` с GBDT — фактически копировал деревья и испортил бленд на `-0.00121`), `FeedGraph` принципиально иначе обрабатывает последовательность и 128d-геометрию: даже в v1 на `500k` шагов он дал **`0.38368` соло** и **`+0.00351` буста** в `0.5/0.5` бленде с `blend-top3` (**0.38527**).
3. **Почему подаём полные ленты (`neg_per_feed=0`) и сортируем по длинам через `attention_budget`:**
   - Сэмплинг негативов разрушает статистику распределения кандидатов и ломает контекстные агрегаты (`_rk`, `_dm`, `cat_share_feed`). А отсечение до top-30 (`Tournament`) провалилось на `-0.01191`.
   - При длинах лент `C <= 300`, `H <= 256` единый паддинг до `611` убивает утилизацию GPU. Поэтому батчи нарезаются динамически: `group_by_lengths` (`lexsort((c, h // 32))`) + `feed_batches` ограничивает `(B_micro) * (1 + C_max + H_max)^2 <= attention_budget` (`1_000_000`), а суммарный лосс внутри микробатчей корректно взвешивается по числу лент (`count / total_count`).
4. **Почему `gapcat` (`x - max_in_cat`, H-059) убрали из GBDT, но добавили в нейросеть:**
   - В деревьях GBDT разностная внутрикатегорийная фича дала шумный сдвиг (`-0.00042`), тогда как в нейросетях для внутриленточного `PLE-16` непрерывное нормирование относительно лидера категории даёт чистый сигнал конкуренции без перестройки всех сплитов.
5. **Почему отбросили отдельный next-item претрейн (`HistorySASRec`), перейдя к сквозному претрейну `H-074`:**
   - Next-item prediction по одной лишь истории (`HistorySASRec`) не видит контекста выдачи и пары `(U, C)`, упёрся в `0.35094` (plateau `0.35075`) и не усилил GBDT (`0.37579..0.37653` vs `0.37652`).
   - В `H-074` претрейн делается тем же ранжирующим графом на **`2.39M` лент (`06–16.09`) по реальному целевому действию ленты (`listwise_softmax`)** без `tabular`/`cf1`/`item_stats`, после чего чекпоинт загружается с `strict=False` для доподключения zero-init `TabularEncoder` на окне `17–19.09`.
6. **Почему в `v2+` внесена серия критических фиксов и стабилизаторов (`FeedGraph v2+`):**
   - **Баг `_one_hot`:** прежний `category.clamp(0, N_CATEGORIES - 1)` склеивал неизвестные категории (`< 0`) с категорией `0`, генерируя ложные рёбра `same = 1` и активируя `cat_token[0]`. Исправлено на `valid & (category >= 0) & (category < N_CATEGORIES)`.
   - **Взрыв `pointwise=True`:** старый `silu(scores) / weights.sum(-1).clamp_min(1e-6)` уходил в деление на `1e-6` при `silu < 0` и взрывался. Заменено на зануление маски *до* активации (`safe_scores`) и два стабильных режима: `"hstu"` (`silu / N_valid`) и `"softplus"` (`softplus / sum`).
   - **Дисбаланс масштабов инициализации (`fix_init=True`):** 128d-эмбеддинги после L2-нормировки имеют компоненты со std `~1/sqrt(128) ≈ 0.088`, а стандартная инициализация `nn.Embedding` имела `std=1.0`, заглушая контент в ~`50×` на старте. Теперь `item`/`user` (`bias=False`) инициализируются `normal_(std=0.25)`, а все дискретные эмбеддинги — `normal_(std=0.05)`.
   - **`tabular_norm="log1p"` + `TabularEncoder` + `collab_row_dropout`:** сырые счётчики `it_n`/`cf_sum` без лог-сжатия и явной NaN-маски разбалансировали градиенты и переобучали `500k` к `28.4%` покрытию train (что вероятно и добило `history=0` с `0.3872` до `0.3587`). Signed `log1p` + zero-init MLP + `collab_row_dropout=0.2` страхуют контентный бэкбон и улучшают перенос на `46.5%` cold-start теста.
   - **Регуляризация и выбор чекпоинта:** `EMA=0.9995`, `keep_last=False` (лучший по val, а не последний шаг), `no_decay` для `ndim < 2`, `Embedding.weight` и edge-bias скаляров, `betas=(0.9, 0.98)`.
7. **Почему написали ортогональный `DecoupledTransformerRanker` (`H-077`):**
   - Для финального ансамбля нужна вторая нейросеть на тех же индуктивных + `PLE-16` + `TabularEncoder` входах, но с принципиально другой архитектурой: **3 стадии вместо плоского графа** (`HistoryEncoder([U|H])` -> `SoftPairPooling + Cross-Attn(C->[U|H])` -> `Set-Attn(C<->C)`) и **без `CATEGORY`-хабов**.

---

## 3. Текущие реализованные архитектуры (ветка `feat/feed-graph-v2`)

### 3.1. Сравнительная таблица всех архитектур

| Свойство | `NNRanker` ([`model.py`](../src/avito_rank/nn/model.py)) | `MonoTransformer` ([`mono_transformer.py`](../src/avito_rank/nn/mono_transformer.py)) | `FeedGraph v1` (база `0.38368`) | `FeedGraph v2+` ([`feed_graph.py`](../src/avito_rank/nn/feed_graph.py)) | `DecoupledTransformer` ([`decoupled.py`](../src/avito_rank/nn/decoupled.py)) |
|---|---|---|---|---|---|
| Конфиг `arch` | `"decoder"` | `"mono_neuromorphic"` | `"feed_graph"` | `"feed_graph"` | `"decoupled"` |
| Топология внимания | Только `C <-> C` | `[U \| H \| C]`, self-attn с маской | `[U \| H \| C \| Cat]` единый граф | `[U \| H \| C \| Cat]` единый граф | `[U\|H]` -> `C->[U\|H]` -> `C<->C` |
| Узлы категорий (`Cat`) | Нет | Нет | 54 хаба (баг `-1 -> 0` в v1) | 54 хаба (фикс `_one_hot`) | **Нет** |
| Парный edge-bias | Нет | Нет | Глобальные `cos[H]`, `cat[H]` | **Типизированные** `16xH` + `C->H recency[H]` | Глобальные `cos[H]`, `cat[H]` (+`recency` в cross) |
| Попарный векторный пулинг | Нет | Ручные агрегаты в PLE | Через attention + `Cat` | Через attention + `Cat` + 55 PLE | `SoftPairPooling` (4 метрики × 4 гейта × 5 агрегатов) |
| Нормы и FFN | `LayerNorm` / `GELU` | `LayerNorm` / `GELU(4w)` | `LayerNorm` / `GELU(2w)` | `RMSNorm` + `QK-Norm` + `SwiGLU` | `RMSNorm` + `QK-Norm` + `SwiGLU` |
| Входы `PLE` / `Skip` | Нет | 26 фич (quantiles) / `+4` skip | Только `Linear(5, w)` `f1..f5` | **55 фич FP32 `PLE-16`** / **`+10` skip** | **55 фич FP32 `PLE-16`** / **`+10` skip** |
| Табличный энкодер | Нет | `TabularEncoder` (без drop) | `Linear(14, w)` (`none`) | `TabularEncoder` (`log1p` + `row_dropout`) | `TabularEncoder` (`log1p` + `row_dropout`) |
| Фикс масштаба инита | Нет | Нет | Нет (`std=1.0` для emb) | `fix_init`: `item/user=0.25`, `emb=0.05` | Всегда включён (`item/user=0.25`, `emb=0.05`) |
| Pointwise внимание | Нет | Нет | Взрывался (`silu < 0`) | Фикс: `"hstu"` / `"softplus"` | Softmax (`SDPA`) |
| Типовые параметры | — | — | `603k`–`621k` (`128/3/4`) | `621k` (`fixes`), `962k` (`rich`), `4.03M` (`256/4/8`) | `3.30M` (`192/6/2+2+2`) |

### 3.2. Общие строительные блоки ([`components.py`](../src/avito_rank/nn/components.py), [`data.py`](../src/avito_rank/nn/data.py), [`training/nn.py`](../src/avito_rank/training/nn.py))

1. **Нормализация векторов (`normalize_feed_vectors`):**
   `c_emb`, `h_emb`, `user` переводятся в `float32`, NaN/Inf зануляются, отсутствующие (`c_missing`, `h_missing | h_pad`) зануляются, все валидные 128d-векторы L2-нормируются (`F.normalize(..., dim=-1)`).
2. **Внутриленточные контекстные фичи (`compute_feed_numeric_features`, FP32):**
   Всего **`N_NUMERIC_FEATURES = 55`** скаляров, из которых **`N_SKIP_SCALARS = 10`** (`SKIP_INDICES = (5, 6, 9, 10, 11, 33, 34, 37, 38, 39)`) пробрасываются напрямую в финальную голову `self.score` через конкатенацию `[candidates, skip_scalars]`. В состав входят `f1..f5`, сходство с пользователем (`to_user`), сходства с историей (`best`, `mean`, `recent8`, `h_max_s1`, `h_top5_mean`), сходства с другими кандидатами в ленте (`cc_max`, `cc_mean`), доля категории в ленте (`cat_share_feed`), относительные `_dm` (вычитание среднего по ленте), `_rk` (ранг в ленте `[0, 1]`) и отрыв от лидера категории (`x - max_in_cat`, H-059). Точный векторный энкодер `PiecewiseLinearEncoder` режет каждую из 55 фич по **16 квантильным бинам** (`numeric.edges`) в FP32 и проецирует через zero-init 2-слойный MLP.
3. **Табличная ветка (`TabularEncoder`):**
   Принимает 14 колонок `MONO_TABULAR_COLUMNS = ("it_n", "it_pos", "it_ctr", "it_pos_mean", "it_top10", "cf_sum", "cf_rec", "cf_max", "cf_nh", "cf_own", "cf_sum_dm", "cf_sum_rk", "cf_max_dm", "cf_max_rk")`, при необходимости дополняемых 10 фичами `GD1_COLUMNS` из [`src/avito_rank/features/gd1.py`](../src/avito_rank/features/gd1.py) (`gd1_ch_max`, `gd1_ch_mean`, `gd1_ch_top5`, `gd1_hc_max`, `gd1_hc_mean`, `gd1_cc_max`, `gd1_cc_mean`, `gd1_cu_cos`, `gd1_shift_cos`, `gd1_shift_norm`).
   - В режиме `tabular_norm="log1p"`: `signed_log1p(x) = sign(x) * log1p(|x|)`, конкатенация с бинарной маской пропусков (`isnan`) -> вектор размерности `2 * T`, `LayerNorm`, 2-слойный MLP с **zero-init выходного слоя**.
   - **`collab_row_dropout`:** во время `self.training` для случайной доли кандидатов (`p = 0.2`) вся табличная строка заменяется на `NaN` — имитирует `46.5%` cold-start теста и мешает сети полагаться только на переобученные счётчики окна `17–19.09`.
4. **Оптимизация (`training/nn.py`):**
   - Лосс: `listwise_softmax` (`ListwiseSoftmax` в [`src/avito_rank/losses/listwise.py`](../src/avito_rank/losses/listwise.py)).
   - Оптимизатор: `AdamW` c `betas=(0.9, 0.98)` и разделением на `decay` / `no_decay` (`weight_decay=0` для `param.ndim < 2`, всех `Embedding.weight`, а также `bias_cos`, `bias_cat`, `bias_recency`).
   - Расписание LR: линейный warmup (`warmup` шагов) + cosine decay до `5%` от пикового LR.
   - Стабилизация: gradient clipping (`grad_clip=1.0`), `EMA = 0.9995`, `eval_amp = False` (FP32 инференс), выбор лучшего чекпоинта на валидации (`keep_last=False`).
   - Трансфер `init_weights` (`H-074`): загрузка `model.pt` по пути или ID эксперимента со `strict=False`, плюс синхронизация квантильных бинов `numeric.edges` / `numeric_bins` между претрейном и дообучением.

### 3.3. Архитектура A: `FeedGraphRanker` (v1 -> v2+)

```mermaid
flowchart LR
    U["USER (1 токен)<br/>user(128->W) + hist_len + type[0]"]
    H["HISTORY (<=256 токенов)<br/>item + cat + type + src + recency + miss + type[1]"]
    C["CANDIDATES (<=300 токенов)<br/>item + cat + miss + f1..5 + feed_len + PLE-16 + Tabular + type[2]"]
    Cat["CATEGORY HUBS (<=54 активных)<br/>cat_token(0..53) + type[3]"]

    U <-->|"self + cos/cat"| H
    U -->|"edge: cos, same, pair_type"| C
    H -->|"edge: cos, same, pair_type, recency_ch"| C
    H <-->|"same_cat=1"| Cat
    C <-->|"edge: cos, same, pair_type"| C
    Cat <-->|"same_cat=1 (агрегация H+C)"| C
    Cat <-->|"pair_type"| Cat

    C --> Readout["RMSNorm + concat 10 skip_scalars -> MLP(W) -> score"]
```

**Ключевые особенности `FeedGraphRanker` (код см. в Приложении 6.1):**
- **Матрица допустимых рёбер `rule` (`4 x 4`):**
  - `USER` (0): видит `[U, H]`, **не видит** `C, Cat`.
  - `HISTORY` (1): видит `[U, H]`, **не видит** `C, Cat` (нет утечки кандидатов в представление пользователя/истории).
  - `CANDIDATE` (2): видит `[U, H, C, Cat]` (если `candidate_attention=False`, видит только себя по диагонали `C`).
  - `CATEGORY` (3): видит `[H, C, Cat]`, **не видит** `U`. Узел категории работает как 2-хоповый аггрегатор (`H + C -> Cat -> C` на следующем слое), собирая статистику по каждой категории за `O(C + H)` внимания!
- **Парные bias логитов внимания в `GraphLayer`:**
  - В v1: единые по всем рёбрам `bias_cos[heads] * cos + bias_cat[heads] * same`.
  - В v2+ (`typed_edge_bias=True`): отдельные матрицы `bias_cos[16, heads]` и `bias_cat[16, heads]` (по 1 на каждую из `4 x 4 = 16` пар типов `(src_type, dst_type)`), плюс `bias_recency[heads] * (log1p(pos_h) / log(257))` исключительно на рёбрах `C -> H`.
  - **Критический пробел (для нового архитектора):** `h_type` (клик vs просмотр vs избранное) и `h_source` **не участвуют** в парных edge-bias на `C -> H`, попадая только в начальный `h_tokens` до прогона слоёв!
- **Pointwise vs Softmax (`GraphLayer`):**
  - В режиме `"softmax"` (`pointwise=False`): `F.scaled_dot_product_attention` с `attn_mask` (в `modern_block=True` — с `RMSNorm`, `QK-Norm` по `head_dim`, и `SwiGLU`). Для паддинг-запросов открыто единственное ребро на узел `0` (`USER`), гарантируя отсутствие `NaN` без лишнего ветвления.
  - В режиме `"hstu"`: `silu(safe_scores).masked_fill(mask, 0) / (~mask).sum(-1).clamp_min(1)` — нормировка на число валидных соседей, сохраняющая *магнитуду* сходства (больше релевантных событий в истории -> сильнее отклик, без затухания softmax на длинных лентах `101-300`).
- **Серия запланированных экспериментов Steps A–D (`configs/E-20261128-*`):**
  - `v2-tabnorm`: чисто 1 фактор — `tabular_norm="log1p"` на `300k` шагах.
  - Step A (`v2-fixes`, **`621,337`** params): + `fix_init=True` (`_one_hot`, `0.25/0.05`, `EMA`, `no_decay`, `betas=(0.9, 0.98)`, `budget=1M`). Local GPU CUDA smoke (`2` шарда, 4 шага) проверен.
  - Step B (`v2-rich`, **`962,061`** params): + `typed_edge_bias`, `modern_block`, `use_numeric_ple`, `collab_row_dropout=0.2`. Smoke `0.31048`.
    - **GPU-предупреждение (28.11):** `typed_edge_bias=True` материализует `[B, L, L, heads]` int64-gather + scatter в backward. На A100 (`B=8, L=557`) это **1482 ms/шаг** против **10.6 ms** без него; `modern_block` добавляет только ~3 ms. До оптимизации bias запускать графы с `typed_edge_bias=False` (`E-20261128-nn-feed-graph-v2-fast-ple`).
  - Step C (`H-074` pretrain `256/4/8`, **`3,959,073`** params -> finetune **`4,032,801`** params): претрейн контента `200k` шагов на `2.39M` лент (`< 2026-09-17`, `lr=5e-4`) -> дообучение `300k` шагов на `17–19.09` (`lr=3e-4`, `init_weights` `strict=False`, при прохождении `gd1` гейта + `GD1_COLUMNS`). Smoke `0.31811 -> 0.33093`.
  - Step D (`v2-hstu`, **`962,061`** params): проверка `pointwise="hstu"` vs `"softmax"` на срезе `101-300`. Smoke `0.31492`.

### 3.4. Архитектура B: `DecoupledTransformerRanker` (`H-077`)

```mermaid
flowchart LR
    UH["Stage 1: HistoryEncoder<br/>[U | H] self-attn (enc=2)<br/>без кандидатов C"] --> Mem["memory = [u_enc | h_enc]"]
    Mem --> Pool["SoftPairPooling (FP32)<br/>4 метрики x 4 гейта (от h_enc) x 5 агрегатов -> MLP(W)"]
    Mem --> Cross["Stage 2: Cross-Attn C -> [U | H]<br/>(cross=2, recency+cos+same)<br/>без C<->C конкуренции"]
    C0["c_tokens + PLE-16 + Tabular"] --> Pool
    Pool -->|"add to C"| Cross
    Cross --> Set["Stage 3: Set-Attn C <-> C<br/>(set=2, cos_cc + same_cc)<br/>БЕЗ Cat-хабов"]
    Set --> Out["RMSNorm + concat 10 skip -> MLP(W) -> score"]
```

**Ключевые особенности (`src/avito_rank/nn/decoupled.py`, `192/6`, `2+2+2`, **`3,299,212`** params, smoke `0.30529`):**
- **Stage 1 (`HistoryEncoder`):** кодирует `[U | H]` независимо от кандидатов (`enc_layers=2`, `cos_mm`, `same_mm`).
- **`SoftPairPooling` (FP32):** строит `[B, K=4, C, H]` матрицу сходств (`K=0`: точечный `cos(c, h)`; `K=1..3`: обученные линейные проекции `128 -> 48`, нормированные по L2) и 4 скалярных гейта важности событий истории из контекстуализованного `h_enc` (`g = sigmoid`, `log_g = logsigmoid`). Далее по всем валидным парам и отдельно по однокатегорийным (`same_cat`) считаются не-нормализованные soft-max (`tau * logsumexp(sim / tau + log_g)`, стартовый `tau = 0.05`) и 3 мягких счётчика `log1p(sum sigmoid((sim - t) / 0.03) * g)` для обучаемых порогов `(0.6, 0.8, 0.9)`. Итого вектор размерности `4 * 4 * (2 + 3) = 80` проецируется в `width`.
- **Stage 2 (`Cross-Attn C -> [U | H]`):** кандидаты без взаимной конкуренции читают память истории с `cos_cm`, `same_cm`, `recency`.
- **Stage 3 (`Set-Attn C <-> C`):** моделирует конкуренцию кандидатов внутри ленты напрямую через `cos_cc`, `same_cc` (без промежуточных `Cat`-хабов).

### 3.5. Ранний `MonoTransformerRanker` ([`mono_transformer.py`](../src/avito_rank/nn/mono_transformer.py))
- После удаления `NeuromorphicSTM` остался чистый single-stack энкодер `[U | H | C]` на `nn.TransformerEncoderLayer(width, heads, 4*width, norm_first=True)`, без `Cat`-хабов, без парных edge biases, с 26 квантильно-забинненными числовыми фичами и `+4` skip-скалярами. Исторически сохраняется для воспроизводимости старых чекпоинтов (`0.363–0.3645`), дальше не развивается.

---

## 4. Находки в коде и узкие места для нового Solo Transformer

Ниже — **конкретные структурные проблемы текущих сетей**, выявленные прямо по коду и метрикам, которые новый «крутой» solo-трансформер должен решить в первую очередь:

1. **Математическое вырождение `Cross-Attn` и `Graph` на срезе `history = 0` (где `fg500k` упал с `0.3872` до `0.3587`!):**
   - Посмотрите на `FeedGraph` и `Decoupled` при `h_len = 0` (все `h_pad == True`): единственный валидный ключ в памяти — это токен **`USER` (`index 0`)**.
   - В `Cross-Attn` (`Decoupled`, Stage 2) `softmax` по единственному ключу `U` для *каждого* кандидата `c` всегда даёт вес `1.0`, поэтому возвращённый `message_c = v_U` **идентичен для всех кандидатов в ленте**! В `FeedGraph` при `H=0` внимание `C -> U` работает почти так же константно, а вся дискриминация ложится на `item(c)`, `floats`, `tabular` и `C <-> C`/`Cat` — причём без мультипликативного взаимодействия векторов `(c_emb ⊙ u_emb)` в пространстве `width` (`to_user` входит лишь как 1 скаляр в `floats`/`PLE`).
   - *Следствие:* архитектура должна иметь **явное покоординатное / билинейное взаимодействие `C` и `U`** (`c_emb * u_emb`, проекции `128 -> R` для `(c, u)`, gated conditioning `FiLM(u) -> C`, или отдельный MoE/адаптивный роутинг под `h_count == 0`) и не терять ранжирование `U` при пустой истории.

2. **Смазывание внимания и некалиброванная конкуренция на длинных лентах `101-300` (`0.2781` vs `5-20: 0.5831`):**
   - В `FeedGraph` при `L ≈ 611` у каждого кандидата в `softmax` до `300` других кандидатов и до `256` элементов истории конкурируют за сумму весов `= 1`.
   - Позитив в ленте из 250 элементов часто проигрывает не из-за низкого качества эмбеддинга, а потому что однокатегорийная масса или шумная длинная история размывает внимание (в `fg500k` `recall@30 = 0.404`, `miss@30 = 6190`).
   - *Направления:* разделение бюджетного внимания (или `hstu` / не-нормализованные отклики / Top-k sparse attention), внутрикатегорийная группировка без информационного бутылочного горлышка одного вектора `Cat` (`54` фиксированных узла не различают подкластеры внутри одной категории!), а также прямая нормализация признаков относительно конкурентов в категории.

3. **Бедность парных представлений `128d` в графе и слепота edge-bias к типу события истории:**
   - В `FeedGraph` пара `(c, h)` обменивается в edge-bias только тремя числами: глобальным `cos`, бинарным `same_cat` и позицией `recency_ch`.
   - **Ни в `FeedGraph`, ни в `Decoupled` bias не учитывает `h_type` (клик/показ/избранное/корзина) и `h_source` напрямую на ребре `C <-> H`**! А ведь один глобальный 128d cosine часто зашумлён (две разные по цене/подтипу вещи могут иметь высокий глобальный косинус, или наоборот — совпадать только по части компонент).
   - **Идея:** мульти-подпространственное внимание / Factorized Bilinear / Hadamard pair features по 128d (как обобщение `SoftPairPooling` + edge-conditioned bias от `(h_type, h_source, recency_bucket, same_cat, sim_subspaces)`).

4. **Дисбаланс скоростей обучения «лёгких таблиц» (`17–19.09`) vs «глубокого контента» и `46.5%` cold-start на test:**
   - В окне `17–19.09` всего `758k` лент (~`28.4%` ненулевых `cf1`, `~65%` item coverage на val), и `500k` шагов прогоняют это окно десятки раз. Мощная `tabular` ветка быстро снижает train-лосс за счёт заучивания коллаборативных сигналов, подавляя градиенты в контентную часть (в результате на val/test при падении покрытия до `18.1%` и `46.5%` новых айтемов модель деградирует).
   - *Направления:* двухфазный `H-074` претрейн (`2.39M` лент без таблиц -> finetune с таблицами), `collab_row_dropout`, ортогональный disentanglement/gating между контентной и коллаборативной оценкой (с явным confidence/coverage-гейтингом в `score`!), включение `gd1` (10 cold-start граф-диффузионных фич).

5. **Ограничения функции потерь `ListwiseSoftmax`:**
   - По логу ошибок **`n_pos = 1` формирует `74.9%` всей потери NDCG**, а **`~62.5%` позитивных ошибок лежат внутри `top-30`**.
   - Плоский `ListwiseSoftmax` тратит равный градиент на ошибки на позициях `50 vs 150` (почти ноль в NDCG!) и плохо калиброван при `n_pos > 1`, плюс train-ленты имеют сильный позиционный байес продового ранжировщика (`6%` vs `1%`).
   - *Направления:* `LambdaNDCG` / ΔNDCG-взвешенные парные/списочные потери, гибрид `Listwise + Calibrated BCE / ListMLEPos`, каскадное/EM дебайесирование экспозиции train.

---

## 5. Открытые гипотезы и чек-лист для архитектора

### 5.1. Запланированные эксперименты текущей ветки
- **`H-073` (`FeedGraph v2+`, Steps A/B/D):** измерить по отдельности эффект `log1p TabularEncoder` + `fix_init` + `EMA/no_decay` (`tabnorm`, `v2-fixes`), затем богатого графа (`typed_edge_bias + modern_block + PLE-16 + collab_row_dropout=0.2` в `v2-rich`), затем `pointwise="hstu"` на срезе `101-300`.
- **`H-074` (Content Graph Pretrain `2.39M` -> Finetune `256/4/8`):** проверить, лечит ли претрейн на ранних `2.39M` лентах просадку `history=0` и cold-start при масштабировании в 4× больше параметров (`4.03M`).
- **`H-063` (`gd1` 2-hop personalized diffusion):** 10 cold-start фич на совместной граф-структуре (`gd1.py`) для подачи в `tabular_columns` наряду с `14` базовыми фичами.
- **`H-077` (`DecoupledTransformerRanker`):** проверка 3-стадийного трансформера с `SoftPairPooling` как соло-кандидата и третьей компоненты бленда `blend-top3 + FeedGraph v2+ + Decoupled`.

### 5.2. Исследовательский бэклог (гипотезы уровня H-067..H-070 и next-gen)
- **`H-067` (`itd1`):** усиленные item-temporal / cold-start дескрипторы (проверка без заглядывания в будущее).
- **`H-068` (`Sinkhorn Optimal Transport`):** дифференцируемое сопоставление множеств `C <-> H` через транспортную матрицу (вместо обычного softmax по каждой строке `c` отдельно — естественная конкуренция за "бюджет внимания" истории).
- **`H-069` (`Intent Capsules / Multi-Interest Routing`):** кластеризация истории в `K` латентных интересов пользователя (`H -> K` слотов через маршрутизацию/cross-attention) до матчинга с `C`, чтобы длинная шумная история `H=256` не глушила редкий нишевый интерес.
- **`H-070` (`Seller / Structural Proxy`):** структурные прокси на уровне графа/сходства без утечки ID.
- **Продвинутые исследовательские идеи:**
  - **TTT (`Test-Time Training`) / быстрая адаптация на `H`:** одно/двухшаговый градиентный апдейт весов персонализированной головы на истории конкретного пользователя в момент инференса.
  - **Гиперболическая геометрия (Poincaré / Lorentz):** для иерархии категорий/подкатегорий внутри `128d` вместо плоского косинуса.
  - **EM / Cascade click model:** разделение `P(click) = P(examine | train_pos) * P(relevant | U, H, C)` для снятия позиционного байеса продового ранжировщика на train.
  - **Predictive Coding / самообучаемый aux-loss на истории:** предсказание маскированного свежего события `H[0]` из остальной истории `H[1:]` прямо внутри того же ранжирующего прохода (в отличие от изолированного `SASRec`).
  - **Wide-pool negatives:** расширение негативов для контрастного обучения представлений (строго без переноса парных `f1..f3`!).

### 5.3. Задачник для проектирования нового Solo Transformer
Чтобы новая архитектура действительно заменила ансамбль с GBDT (`> 0.3855–0.388+`) при лимите кластера **<= 20 часов на A100** и ~`300k–500k` шагов:
1. **Единый чистый трансформер без «костыля» 54 узлов `Category` или с его сильной заменой:** предложите индуктивный механизм группировки внутри категории и межкандидатной конкуренции `C <-> C`, масштабируемый от `C=5` до `C=300`.
2. **Устойчивость к `history = 0` и `history = 256`:** покажите, как один бэкбон бесшовно работает при пустой истории (билинейные/Hadamard взаимодействия `C ⊙ U`, scalar gating) и при `256` зашумлённых событиях (multi-interest routing / Sinkhorn / recency + `event_type`/`event_source`-edge conditioning).
3. **Экспрессивность на `128d` эмбеддингах + табличные фичи без «перетягивания градиента»:** как соединить контентное ядро, мульти-подпространственные попарные сигналы (`SoftPairPooling` / multi-head bilinear attention), `PLE-16` и `cf1`/`it_*`/`gd1` так, чтобы контент не деградировал при `collab_row_dropout` и `46.5%` cold-start.
4. **Лосс под `NDCG@all` (`n_pos=1` = 74.9% потерь, top-30 = 62.5% потерь):** какой listwise / ΔNDCG-взвешенный surrogate + exposure debiasing даст лучший баланс recall (на `101-300`) и точности (в `top-30`).

---

## 6. Приложение: Актуальный исходный код и конфиги (`feat/feed-graph-v2`)

Для точной детализации без поиска по разным модулям:
- Базовые блоки, `RMSNorm`, `SwiGLU`, `TabularEncoder`, `PiecewiseLinearEncoder` (`PLE-16`), 55 фич `compute_feed_numeric_features`: [`src/avito_rank/nn/components.py`](../src/avito_rank/nn/components.py)
- Загрузчик лент, кэшей и темпоральный гейт `validate_tabular_config`: [`src/avito_rank/nn/data.py`](../src/avito_rank/nn/data.py)
- Тренировочный цикл, `EMA`, `no_decay`, `init_weights`, `attention_budget`: [`src/avito_rank/training/nn.py`](../src/avito_rank/training/nn.py)
- 2-хоповая диффузия `gd1`: [`src/avito_rank/features/gd1.py`](../src/avito_rank/features/gd1.py)
- Списочные функции потерь: [`src/avito_rank/losses/listwise.py`](../src/avito_rank/losses/listwise.py)

### 6.1. `src/avito_rank/nn/feed_graph.py`

```python
"""Heterogeneous feed graph ranker (GNN-2 / v2+).

One graph per feed: a user node, up to 256 history nodes, up to 300 candidate nodes and
one node per category present in the feed. Edges are typed by node types
(U/H -> U/H, C -> everything, Cat -> H/C/Cat); attention logits get a learned edge bias
from cos(node_i, node_j), same-category and history recency. Everything is inductive:
nodes are built from content vectors and categorical codes, never from item/user IDs.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .components import (
    N_CATEGORIES,
    N_NUMERIC_FEATURES,
    N_SKIP_SCALARS,
    PiecewiseLinearEncoder,
    RMSNorm,
    SwiGLU,
    TabularEncoder,
    compute_feed_numeric_features,
    init_token_scales,
    normalize_feed_vectors,
    normalize_pointwise_mode,
)
from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE

USER, HISTORY, CANDIDATE, CATEGORY = 0, 1, 2, 3
N_TYPES = 4
_normalize_pointwise_mode = normalize_pointwise_mode


class GraphLayer(nn.Module):
    """Typed attention with cos / same-category / recency edge bias."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, pointwise=False,
                 typed_edge_bias: bool = False, modern_block: bool = False):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads = width, heads
        self.head_dim = width // heads
        self.pointwise_mode = normalize_pointwise_mode(pointwise)
        self.typed_edge_bias = typed_edge_bias
        self.modern_block = modern_block

        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

        if modern_block:
            self.norm1 = RMSNorm(width)
            self.norm2 = RMSNorm(width)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.ff = SwiGLU(width, dropout)
        else:
            self.norm1 = nn.LayerNorm(width)
            self.norm2 = nn.LayerNorm(width)
            self.q_norm = None
            self.k_norm = None
            self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(2 * width, width))

        if typed_edge_bias:
            self.bias_cos = nn.Parameter(torch.zeros(N_TYPES * N_TYPES, heads))
            self.bias_cat = nn.Parameter(torch.zeros(N_TYPES * N_TYPES, heads))
            self.bias_recency = nn.Parameter(torch.zeros(heads))
        else:
            self.bias_cos = nn.Parameter(torch.zeros(heads))
            self.bias_cat = nn.Parameter(torch.zeros(heads))
            self.bias_recency = None

    def _edge_bias(self, cos: torch.Tensor, same: torch.Tensor,
                   pair_type: torch.Tensor | None, recency_ch: torch.Tensor | None) -> torch.Tensor:
        if self.typed_edge_bias:
            w_cos = self.bias_cos[pair_type].permute(0, 3, 1, 2)
            w_cat = self.bias_cat[pair_type].permute(0, 3, 1, 2)
            bias = w_cos * cos[:, None] + w_cat * same[:, None]
            if recency_ch is not None:
                bias = bias + self.bias_recency[None, :, None, None] * recency_ch[:, None]
            return bias
        return (self.bias_cos[None, :, None, None] * cos[:, None]
                + self.bias_cat[None, :, None, None] * same[:, None])

    def forward(self, x: torch.Tensor, cos: torch.Tensor, same: torch.Tensor,
                pair_type: torch.Tensor | None, recency_ch: torch.Tensor | None,
                mask: torch.Tensor) -> torch.Tensor:
        b, length, width = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, length, self.heads, self.head_dim)
        k = k.view(b, length, self.heads, self.head_dim)
        v = v.view(b, length, self.heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        bias = self._edge_bias(cos, same, pair_type, recency_ch)

        if self.pointwise_mode == "softmax":
            all_masked = mask.all(dim=-1, keepdim=True)
            attn_mask = bias.to(q.dtype).masked_fill(mask & ~all_masked, float("-inf"))
            message = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
        else:
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim) + bias.to(q.dtype)
            # Zero masked entries BEFORE activation so silu/softplus never sees -inf.
            safe_scores = scores.masked_fill(mask, 0.0)
            if self.pointwise_mode == "hstu":
                weights = F.silu(safe_scores).masked_fill(mask, 0.0)
                valid_count = (~mask).sum(-1, keepdim=True).clamp_min(1).to(weights.dtype)
                weights = weights / valid_count
            else:  # softplus
                weights = F.softplus(safe_scores).masked_fill(mask, 0.0)
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
            weights = self.dropout(weights)
            message = weights @ v

        message = message.transpose(1, 2).contiguous().view(b, length, width)
        x = x + self.dropout(self.out(message))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class FeedGraphRanker(nn.Module):
    def __init__(self, width: int = 128, layers: int = 3, heads: int = 4, dropout: float = 0.1,
                 pointwise=False, candidate_attention: bool = True,
                 tabular_features: int = 0, tabular_norm: str = "none",
                 typed_edge_bias: bool = False, modern_block: bool = False,
                 fix_init: bool = False, collab_row_dropout: float = 0.0,
                 use_numeric_ple: bool = False, numeric_bins=None):
        super().__init__()
        if tabular_norm not in ("none", "log1p"):
            raise ValueError("tabular_norm must be 'none' or 'log1p'")
        if not 0.0 <= float(collab_row_dropout) <= 1.0:
            raise ValueError(f"collab_row_dropout must be in [0, 1], got {collab_row_dropout}")
        normalize_pointwise_mode(pointwise)
        self.width = width
        self.candidate_attention = candidate_attention
        self.tabular_norm = tabular_norm
        self.typed_edge_bias = typed_edge_bias
        self.use_numeric_ple = use_numeric_ple

        self.item = nn.Linear(128, width, bias=not fix_init)
        self.user = nn.Linear(128, width, bias=not fix_init)
        self.category = nn.Embedding(N_CATEGORY, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.type_emb = nn.Embedding(N_TYPES, width)
        self.cat_token = nn.Embedding(N_CATEGORIES + 1, width)
        self.feed_length = nn.Embedding(301, width)
        self.history_length = nn.Embedding(MAX_HISTORY + 1, width)
        self.missing = nn.Embedding(2, width)
        self.floats = nn.Linear(len(FLOATS), width)

        if use_numeric_ple:
            self.numeric = PiecewiseLinearEncoder(N_NUMERIC_FEATURES, width, bins=numeric_bins)
        else:
            self.numeric = None

        if tabular_features:
            self.tabular = (
                nn.Linear(tabular_features, width) if tabular_norm == "none"
                else TabularEncoder(tabular_features, width, row_dropout=collab_row_dropout)
            )
        else:
            self.tabular = None

        self.layers = nn.ModuleList(
            GraphLayer(width, heads, dropout, pointwise,
                       typed_edge_bias=typed_edge_bias, modern_block=modern_block)
            for _ in range(layers)
        )
        self.norm = RMSNorm(width) if modern_block else nn.LayerNorm(width)
        score_in = width + (N_SKIP_SCALARS if use_numeric_ple else 0)
        self.score = nn.Sequential(nn.Linear(score_in, width), nn.GELU(), nn.Linear(width, 1))

        if fix_init:
            init_token_scales(
                self.item, self.user,
                (self.category, self.event_type, self.event_source, self.recency,
                 self.type_emb, self.cat_token, self.feed_length, self.history_length,
                 self.missing),
            )

    @staticmethod
    def _one_hot(category: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_cat = valid & (category >= 0) & (category < N_CATEGORIES)
        hot = F.one_hot(category.clamp(0, N_CATEGORIES - 1).long(), N_CATEGORIES).float()
        return hot * valid_cat[..., None].float()

    def forward(self, batch: dict) -> torch.Tensor:
        c_pad, h_pad = batch["c_pad"], batch["h_pad"]
        b, c_len = c_pad.shape
        h_len = h_pad.shape[1]
        device = c_pad.device

        c_emb, h_emb, user = normalize_feed_vectors(batch)

        c_count = (~c_pad).sum(1).clamp(max=300)
        h_count = (~h_pad).sum(1).clamp(max=MAX_HISTORY)
        c_tokens = (
            self.item(c_emb)
            + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.missing(batch["c_missing"].long().clamp(0, 1))
            + self.floats(torch.nan_to_num(batch["floats"].float(), nan=0.0, posinf=0.0, neginf=0.0))
            + self.feed_length(c_count)[:, None]
        )
        skip_scalars = None
        if self.numeric is not None:
            numeric, skip_scalars = compute_feed_numeric_features(batch, c_emb, user, h_emb)
            c_tokens = c_tokens + self.numeric(numeric)

        if self.tabular is not None:
            tabular = batch["tabular"].float()
            if self.tabular_norm == "log1p":
                c_tokens = c_tokens + self.tabular(tabular)
            else:
                c_tokens = c_tokens + self.tabular(
                    torch.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0)
                )

        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        h_tokens = (
            self.item(h_emb)
            + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
            + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
            + self.recency(positions)
            + self.missing(batch["h_missing"].long().clamp(0, 1))
        )
        u_token = self.user(user)[:, None] + self.history_length(h_count)[:, None]
        cats = torch.arange(N_CATEGORIES, device=device)
        cat_tokens = self.cat_token(cats)[None].expand(b, -1, -1)

        c_valid = ~c_pad
        h_valid = ~h_pad
        h_hot = self._one_hot(batch["h_category"], h_valid)
        c_hot = self._one_hot(batch["category"], c_valid)
        cat_hot = F.one_hot(cats, N_CATEGORIES).float()[None].expand(b, -1, -1)
        cat_present = (h_hot.sum(1) + c_hot.sum(1)) > 0

        x = torch.cat([u_token, h_tokens, c_tokens, cat_tokens], dim=1)
        node_type = torch.cat([
            torch.zeros(b, 1, dtype=torch.long, device=device),
            torch.ones(b, h_len, dtype=torch.long, device=device),
            torch.full((b, c_len), CANDIDATE, dtype=torch.long, device=device),
            torch.full((b, N_CATEGORIES), CATEGORY, dtype=torch.long, device=device),
        ], dim=1)
        node_mask = torch.cat([
            torch.ones(b, 1, dtype=torch.bool, device=device), h_valid, c_valid, cat_present
        ], dim=1)
        x = x + self.type_emb(node_type)

        with torch.autocast(device_type=device.type, enabled=False):
            emb = torch.cat([
                user[:, None], h_emb, c_emb,
                torch.zeros(b, N_CATEGORIES, 128, device=device),
            ], dim=1)
            one_hot = torch.cat([
                torch.zeros(b, 1, N_CATEGORIES, device=device), h_hot, c_hot, cat_hot,
            ], dim=1)
            cos = emb @ emb.transpose(-1, -2)
            same = one_hot @ one_hot.transpose(-1, -2)

        rule = torch.tensor([
            [True, True, False, False],
            [True, True, False, False],
            [True, True, True, True],
            [False, True, True, True],
        ], device=device)
        allowed = rule[node_type[:, :, None], node_type[:, None, :]]
        eye = torch.eye(allowed.shape[1], dtype=torch.bool, device=device)
        allowed = allowed | eye
        if not self.candidate_attention:
            is_c = node_type == CANDIDATE
            allowed = allowed & ~(is_c[:, :, None] & is_c[:, None, :] & ~eye)

        padding = ~node_mask
        mask = (~allowed)[:, None, :, :] | padding[:, None, None, :]
        # Padded queries attend only to the always-present USER node (index 0) -> zero NaN risk.
        mask = mask.masked_fill(padding[:, None, :, None], True)
        mask[:, :, :, 0] = torch.where(padding[:, None, :], False, mask[:, :, :, 0])

        pair_type = (node_type[:, :, None] * N_TYPES + node_type[:, None, :]) if self.typed_edge_bias else None
        if self.typed_edge_bias and h_len > 0:
            recency_ch = cos.new_zeros(cos.shape)
            rec_norm = (torch.log1p(positions.float()) / math.log(MAX_HISTORY + 1)).masked_fill(h_pad, 0.0)
            recency_ch[:, 1 + h_len:1 + h_len + c_len, 1:1 + h_len] = rec_norm[:, None, :].expand(-1, c_len, -1)
        else:
            recency_ch = None

        for layer in self.layers:
            x = layer(x, cos, same, pair_type, recency_ch, mask)
        x = self.norm(x)
        candidates = x[:, 1 + h_len:1 + h_len + c_len]
        if skip_scalars is not None:
            candidates = torch.cat([candidates, skip_scalars.to(candidates.dtype)], dim=-1)
        return self.score(candidates).squeeze(-1)
```

### 6.2. `src/avito_rank/nn/decoupled.py`

```python
"""Orthogonal decoupled 3-stage transformer ranker for ensembling with FeedGraphRanker.

Architecture:
1. HistoryEncoder([U | H]) encodes user and history independently of candidates.
2. SoftPairPooling + Cross-Attn(C -> [U | H]) matches candidates to history without C-C competition.
3. Set-Attn(C <-> C) models candidate set interactions (no CATEGORY hub nodes).

Uses the same inductive inputs, FP32 PLE-16 numeric context, and TabularEncoder.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .components import (
    N_CATEGORIES,
    N_NUMERIC_FEATURES,
    N_SKIP_SCALARS,
    PiecewiseLinearEncoder,
    RMSNorm,
    SwiGLU,
    TabularEncoder,
    compute_feed_numeric_features,
    init_token_scales,
    normalize_feed_vectors,
)
from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE

_THRESHOLDS = (0.6, 0.8, 0.9)


class SoftPairPooling(nn.Module):
    """Unnormalized soft-max and soft-threshold counts over candidate x history pairs in FP32."""

    def __init__(self, width: int, pair_metrics: int = 4, pair_proj_dim: int = 48, pair_gates: int = 4):
        super().__init__()
        if pair_metrics < 1 or pair_proj_dim < 1 or pair_gates < 1:
            raise ValueError("pair_metrics, pair_proj_dim and pair_gates must be positive")
        self.pair_metrics = pair_metrics
        self.pair_gates = pair_gates
        self.projections = nn.ModuleList(
            nn.Linear(128, pair_proj_dim, bias=False) for _ in range(pair_metrics - 1)
        )
        self.gate_proj = nn.Linear(width, pair_gates)
        self.log_tau = nn.Parameter(torch.full((pair_metrics, pair_gates), math.log(0.05)))
        self.thresholds = nn.Parameter(torch.tensor(_THRESHOLDS, dtype=torch.float32))
        out_dim = pair_metrics * pair_gates * (2 + len(_THRESHOLDS))
        self.mlp = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    @staticmethod
    def _soft_max(logits: torch.Tensor, valid: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        has_pair = valid.any(dim=-1, keepdim=True)  # [B, C, 1]
        masked = logits.masked_fill(~valid[:, None, None, :, :], -1e9)
        lse = torch.logsumexp(masked, dim=-1)  # [B, K, M, C]
        out = tau[None, :, :, None] * lse
        return torch.where(has_pair[:, None, None, :, 0], out, 0.0)

    def forward(
        self,
        cand: torch.Tensor,
        hist: torch.Tensor,
        h_enc: torch.Tensor,
        c_hot: torch.Tensor,
        h_hot: torch.Tensor,
        valid_c_emb: torch.Tensor,
        valid_h_emb: torch.Tensor,
    ) -> torch.Tensor:
        b, c_len, _ = cand.shape
        h_len = hist.shape[1]
        out_dim = self.pair_metrics * self.pair_gates * (2 + len(_THRESHOLDS))
        if h_len == 0:
            return self.mlp(cand.new_zeros((b, c_len, out_dim)))

        with torch.autocast(device_type=cand.device.type, enabled=False):
            cand_f = cand.float()
            hist_f = hist.float()
            metrics = [torch.einsum("bnd,bhd->bnh", cand_f, hist_f)]
            for proj in self.projections:
                cp = F.normalize(proj(cand_f), dim=-1)
                hp = F.normalize(proj(hist_f), dim=-1)
                metrics.append(torch.einsum("bnd,bhd->bnh", cp, hp))
            sims = torch.stack(metrics, dim=1)  # [B, K, C, H]

            gate_logits = self.gate_proj(h_enc.float())  # [B, H, M]
            log_g = F.logsigmoid(gate_logits).permute(0, 2, 1)  # [B, M, H]
            g = torch.sigmoid(gate_logits).permute(0, 2, 1)  # [B, M, H]

            valid_pair = valid_c_emb[:, :, None] & valid_h_emb[:, None, :]  # [B, C, H]
            same_cat = (c_hot @ h_hot.transpose(-1, -2)) > 0.5
            valid_sc = valid_pair & same_cat

            tau = self.log_tau.float().exp().clamp_min(1e-3)
            scaled = sims[:, :, None] / tau[None, :, :, None, None] + log_g[:, None, :, None, :]
            soft_max_all = self._soft_max(scaled, valid_pair, tau).permute(0, 3, 1, 2).reshape(b, c_len, -1)
            soft_max_sc = self._soft_max(scaled, valid_sc, tau).permute(0, 3, 1, 2).reshape(b, c_len, -1)

            thresh = self.thresholds.float()[None, None, :, None, None]
            probs = torch.sigmoid((sims[:, :, None] - thresh) / 0.03) * valid_pair[:, None, None]
            soft_cnt = torch.log1p(torch.einsum("bktch,bmh->bkmtc", probs, g).clamp_min(0.0))
            soft_cnt = soft_cnt.permute(0, 4, 1, 2, 3).reshape(b, c_len, -1)

            pooled = torch.cat([soft_max_all, soft_max_sc, soft_cnt], dim=-1)
        return self.mlp(pooled.to(self.mlp[0].weight.dtype))


class DecoupledAttentionLayer(nn.Module):
    """Pre-RMSNorm attention block with QK-Norm, SDPA, SwiGLU, and pairwise edge biases."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, *,
                 is_cross: bool = False, has_recency: bool = False):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads = width, heads
        self.head_dim = width // heads
        self.is_cross = is_cross
        self.has_recency = has_recency

        self.norm1 = RMSNorm(width)
        self.norm2 = RMSNorm(width)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        if is_cross:
            self.q_proj = nn.Linear(width, width)
            self.kv_proj = nn.Linear(width, 2 * width)
            self.kv_norm = RMSNorm(width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.ff = SwiGLU(width, dropout)
        self.bias_cos = nn.Parameter(torch.zeros(heads))
        self.bias_cat = nn.Parameter(torch.zeros(heads))
        self.bias_recency = nn.Parameter(torch.zeros(heads)) if has_recency else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        same: torch.Tensor,
        mask: torch.Tensor,
        kv: torch.Tensor | None = None,
        recency: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, width = x.shape
        h = self.norm1(x)
        if self.is_cross:
            k_len = kv.shape[1]
            q = self.q_proj(h).view(b, q_len, self.heads, self.head_dim)
            k, v = self.kv_proj(self.kv_norm(kv)).chunk(2, dim=-1)
            k = k.view(b, k_len, self.heads, self.head_dim)
            v = v.view(b, k_len, self.heads, self.head_dim).transpose(1, 2)
        else:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(b, q_len, self.heads, self.head_dim)
            k = k.view(b, q_len, self.heads, self.head_dim)
            v = v.view(b, q_len, self.heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)

        bias = (
            self.bias_cos[None, :, None, None] * cos[:, None]
            + self.bias_cat[None, :, None, None] * same[:, None]
        )
        if self.bias_recency is not None and recency is not None:
            bias = bias + self.bias_recency[None, :, None, None] * recency[:, None]

        all_masked = mask.all(dim=-1, keepdim=True)
        attn_mask = bias.to(q.dtype).masked_fill(mask & ~all_masked, float("-inf"))
        message = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        message = message.transpose(1, 2).contiguous().view(b, q_len, width)
        x = x + self.dropout(self.out(message))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class DecoupledTransformerRanker(nn.Module):
    """3-stage decoupled ranker: HistoryEncoder([U|H]) -> Cross-Attn + SoftPairPooling -> Set-Attn(C<->C)."""

    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        candidate_attention: bool = True,
        enc_layers: int = 2,
        cross_layers: int = 2,
        set_layers: int = 2,
        pair_metrics: int = 4,
        pair_proj_dim: int = 48,
        pair_gates: int = 4,
        tabular_features: int = 0,
        tabular_norm: str = "log1p",
        collab_row_dropout: float = 0.0,
        use_numeric_ple: bool = True,
        numeric_bins=None,
    ):
        super().__init__()
        if tabular_norm not in ("none", "log1p"):
            raise ValueError("tabular_norm must be 'none' or 'log1p'")
        if not 0.0 <= float(collab_row_dropout) <= 1.0:
            raise ValueError(f"collab_row_dropout must be in [0, 1], got {collab_row_dropout}")
        if min(enc_layers, cross_layers, set_layers) < 0:
            raise ValueError("enc_layers, cross_layers and set_layers must be nonnegative")
        self.width = width
        self.candidate_attention = candidate_attention
        self.tabular_norm = tabular_norm
        self.use_numeric_ple = use_numeric_ple

        self.item = nn.Linear(128, width, bias=False)
        self.user = nn.Linear(128, width, bias=False)
        self.category = nn.Embedding(N_CATEGORY, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.type_emb = nn.Embedding(3, width)  # 0: user, 1: history, 2: candidate
        self.feed_length = nn.Embedding(301, width)
        self.history_length = nn.Embedding(MAX_HISTORY + 1, width)
        self.missing = nn.Embedding(2, width)
        self.floats = nn.Linear(len(FLOATS), width)

        self.numeric = PiecewiseLinearEncoder(N_NUMERIC_FEATURES, width, bins=numeric_bins) if use_numeric_ple else None
        if tabular_features:
            self.tabular = (
                nn.Linear(tabular_features, width) if tabular_norm == "none"
                else TabularEncoder(tabular_features, width, row_dropout=collab_row_dropout)
            )
        else:
            self.tabular = None

        self.encoder = nn.ModuleList(
            DecoupledAttentionLayer(width, heads, dropout, is_cross=False) for _ in range(enc_layers)
        )
        self.pair_pool = SoftPairPooling(width, pair_metrics, pair_proj_dim, pair_gates)
        self.cross_layers = nn.ModuleList(
            DecoupledAttentionLayer(width, heads, dropout, is_cross=True, has_recency=True)
            for _ in range(cross_layers)
        )
        self.set_layers = nn.ModuleList(
            DecoupledAttentionLayer(width, heads, dropout, is_cross=False) for _ in range(set_layers)
        )
        self.norm = RMSNorm(width)
        score_in = width + (N_SKIP_SCALARS if use_numeric_ple else 0)
        self.score = nn.Sequential(nn.Linear(score_in, width), nn.GELU(), nn.Linear(width, 1))

        init_token_scales(
            self.item, self.user,
            (self.category, self.event_type, self.event_source, self.recency,
             self.type_emb, self.feed_length, self.history_length, self.missing),
        )

    @staticmethod
    def _one_hot(category: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid_cat = valid & (category >= 0) & (category < N_CATEGORIES)
        hot = F.one_hot(category.clamp(0, N_CATEGORIES - 1).long(), N_CATEGORIES).float()
        return hot * valid_cat[..., None].float()

    def forward(self, batch: dict) -> torch.Tensor:
        c_pad, h_pad = batch["c_pad"], batch["h_pad"]
        b, c_len = c_pad.shape
        h_len = h_pad.shape[1]
        device = c_pad.device

        c_emb, h_emb, user = normalize_feed_vectors(batch)
        c_count = (~c_pad).sum(1).clamp(max=300)
        h_count = (~h_pad).sum(1).clamp(max=MAX_HISTORY)
        c_valid = ~c_pad
        h_valid = ~h_pad

        # --- Stage 1: HistoryEncoder([U | H]) ---
        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        u_token = self.user(user)[:, None] + self.history_length(h_count)[:, None] + self.type_emb.weight[0]
        h_tokens = (
            self.item(h_emb)
            + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
            + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
            + self.recency(positions)
            + self.missing(batch["h_missing"].long().clamp(0, 1))
            + self.type_emb.weight[1]
        )
        memory = torch.cat([u_token, h_tokens], dim=1)
        m_pad = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=device), h_pad], dim=1)

        h_hot = self._one_hot(batch["h_category"], h_valid)
        c_hot = self._one_hot(batch["category"], c_valid)
        with torch.autocast(device_type=device.type, enabled=False):
            m_emb = torch.cat([user[:, None], h_emb], dim=1)
            m_hot = torch.cat([torch.zeros((b, 1, N_CATEGORIES), device=device), h_hot], dim=1)
            cos_mm = m_emb @ m_emb.transpose(-1, -2)
            same_mm = m_hot @ m_hot.transpose(-1, -2)

        enc_mask = m_pad[:, None, None, :].expand(-1, 1, 1 + h_len, -1).clone()
        enc_mask = enc_mask.masked_fill(m_pad[:, None, :, None], True)
        enc_mask[:, :, :, 0] = torch.where(m_pad[:, None, :], False, enc_mask[:, :, :, 0])
        for layer in self.encoder:
            memory = layer(memory, cos_mm, same_mm, enc_mask)

        # --- Stage 2: Candidate tokens + PLE-16 + Tabular + SoftPairPooling + Cross-Attn ---
        c_tokens = (
            self.item(c_emb)
            + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
            + self.missing(batch["c_missing"].long().clamp(0, 1))
            + self.floats(torch.nan_to_num(batch["floats"].float(), nan=0.0, posinf=0.0, neginf=0.0))
            + self.feed_length(c_count)[:, None]
            + self.type_emb.weight[2]
        )
        skip_scalars = None
        if self.numeric is not None:
            numeric, skip_scalars = compute_feed_numeric_features(batch, c_emb, user, h_emb)
            c_tokens = c_tokens + self.numeric(numeric)
        if self.tabular is not None:
            tabular = batch["tabular"].float()
            if self.tabular_norm == "log1p":
                c_tokens = c_tokens + self.tabular(tabular)
            else:
                c_tokens = c_tokens + self.tabular(torch.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0))

        valid_c_emb = c_valid & ~batch["c_missing"].bool()
        valid_h_emb = h_valid & ~batch["h_missing"].bool()
        c_tokens = c_tokens + self.pair_pool(
            c_emb, h_emb, memory[:, 1:], c_hot, h_hot, valid_c_emb, valid_h_emb,
        )

        with torch.autocast(device_type=device.type, enabled=False):
            cos_cm = c_emb @ m_emb.transpose(-1, -2)
            same_cm = c_hot @ m_hot.transpose(-1, -2)
            if h_len > 0:
                rec_h = (torch.log1p(positions.float()) / math.log(MAX_HISTORY + 1)).masked_fill(h_pad, 0.0)
                rec_cm = torch.cat([
                    torch.zeros((b, c_len, 1), device=device),
                    rec_h[:, None, :].expand(-1, c_len, -1),
                ], dim=-1)
            else:
                rec_cm = torch.zeros((b, c_len, 1), device=device)

        cross_mask = m_pad[:, None, None, :].expand(-1, 1, c_len, -1)
        for layer in self.cross_layers:
            c_tokens = layer(c_tokens, cos_cm, same_cm, cross_mask, kv=memory, recency=rec_cm)

        # --- Stage 3: Set-Attn(C <-> C) ---
        with torch.autocast(device_type=device.type, enabled=False):
            cos_cc = c_emb @ c_emb.transpose(-1, -2)
            same_cc = c_hot @ c_hot.transpose(-1, -2)
        eye_c = torch.eye(c_len, dtype=torch.bool, device=device)
        if self.candidate_attention:
            set_mask = c_pad[:, None, None, :].expand(-1, 1, c_len, -1).clone()
            set_mask = set_mask.masked_fill(c_pad[:, None, :, None], True)
            set_mask = torch.where(eye_c[None, None, :, :], False, set_mask)
        else:
            set_mask = (~eye_c)[None, None, :, :].expand(b, 1, -1, -1)
        for layer in self.set_layers:
            c_tokens = layer(c_tokens, cos_cc, same_cc, set_mask)

        c_out = self.norm(c_tokens)
        if skip_scalars is not None:
            c_out = torch.cat([c_out, skip_scalars.to(c_out.dtype)], dim=-1)
        return self.score(c_out).squeeze(-1)
```

### 6.3. `src/avito_rank/nn/mono_transformer.py`

```python
"""Single-stack candidate-set transformer."""
import torch
from torch import nn
from torch.nn import functional as F

from .components import TabularEncoder
from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE


class MonoTransformerRanker(nn.Module):
    def __init__(self, width=128, layers=2, heads=4, dropout=0.1,
                 history_sees_candidates=False, history_attention=True,
                 tabular_features=0, numeric_bins=None, candidate_attention=True):
        super().__init__()
        self.width = width
        self.heads = heads
        self.history_sees_candidates = history_sees_candidates
        self.history_attention = history_attention
        self.candidate_attention = candidate_attention
        self.item = nn.Linear(128, width)
        self.user = nn.Linear(128, width)
        self.category = nn.Embedding(N_CATEGORY, width)
        self.event_type = nn.Embedding(N_TYPE, width)
        self.event_source = nn.Embedding(N_SOURCE, width)
        self.recency = nn.Embedding(MAX_HISTORY, width)
        self.history_length = nn.Embedding(MAX_HISTORY + 1, width)
        self.feed_length = nn.Embedding(301, width)
        self.missing = nn.Embedding(2, width)
        self.segment = nn.Embedding(4, width)
        if numeric_bins is None:
            numeric_bins = [[] for _ in range(26)]
        if len(numeric_bins) != 26:
            raise ValueError("numeric_bins must contain boundaries for all 26 numeric inputs")
        self.bin_names = []
        numeric_width = 0
        for index, edges in enumerate(numeric_bins):
            edges = torch.unique(torch.as_tensor(edges, dtype=torch.float32), sorted=True)
            if not torch.isfinite(edges).all():
                raise ValueError("numeric bin boundaries must be finite")
            name = f"numeric_edges_{index}"
            self.register_buffer(name, edges)
            self.bin_names.append(name)
            numeric_width += max(len(edges) - 1, 1)
        self.numeric = nn.Linear(numeric_width, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width,
                                       dropout=dropout, batch_first=True, norm_first=True)
            for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(width + 4, width), nn.GELU(), nn.Linear(width, 1))
        # Optional branches share the same initial transformer and data-independent RNG state.
        with torch.random.fork_rng(devices=[]):
            self.tabular = TabularEncoder(tabular_features, width) if tabular_features else None

    @staticmethod
    def numeric_values(batch):
        cand = F.normalize(torch.nan_to_num(batch["c_emb"].float()), dim=-1)
        cand = cand.masked_fill(batch["c_missing"].bool()[..., None], 0)
        user = F.normalize(torch.nan_to_num(batch["user"].float()), dim=-1)
        hist = F.normalize(torch.nan_to_num(batch["h_emb"].float()), dim=-1)
        hist = hist.masked_fill((batch["h_missing"].bool() | batch["h_pad"])[..., None], 0)
        return MonoTransformerRanker._numeric_values(batch, cand, user, hist)

    @staticmethod
    def _numeric_values(batch, cand, user, hist):
        valid = ~batch["h_pad"] & ~batch["h_missing"].bool()
        sims = torch.einsum("bnd,bhd->bnh", cand, hist)
        to_user = (cand * user[:, None]).sum(-1)
        if hist.shape[1]:
            masked = sims.masked_fill(~valid[:, None], -torch.inf)
            best = masked.max(-1).values
            newest = (~batch["h_pad"]).cumsum(1) <= 16
            recent = masked.masked_fill(~newest[:, None], -torch.inf).max(-1).values
            best = torch.where(torch.isfinite(best), best, 0)
            recent = torch.where(torch.isfinite(recent), recent, 0)
            mean = (sims * valid[:, None]).sum(-1) / valid.sum(-1).clamp_min(1)[:, None]
        else:
            best = torch.zeros_like(to_user)
            mean = torch.zeros_like(to_user)
            recent = torch.zeros_like(to_user)
        same_category = ((batch["category"][:, :, None] == batch["h_category"][:, None])
                         & (batch["category"][:, :, None] >= 0)
                         & ~batch["h_pad"][:, None]).sum(-1).float()
        floats = torch.nan_to_num(batch["floats"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        raw = torch.cat([floats, torch.stack([to_user, best, mean, recent, same_category], -1)], -1)
        # Cosine context excludes candidates without a valid pair.
        selected = raw[..., [0, 1, 2, 3, 4, 5, 6]]
        valid_c = ~batch["c_pad"]
        valid_user = ~batch["c_missing"].bool() & user.ne(0).any(-1)[:, None]
        valid_hist = ~batch["c_missing"].bool() & valid.any(-1)[:, None]
        context_valid = torch.cat([valid_c[..., None].expand(-1, -1, 5),
                                   (valid_c & valid_user)[..., None],
                                   (valid_c & valid_hist)[..., None]], -1)
        relative = MonoTransformerRanker._relative_features(selected, context_valid)
        return torch.cat([raw, relative, valid_user[..., None].float(),
                          valid_hist[..., None].float()], -1)

    @staticmethod
    def _relative_features(values, valid):
        count = valid.sum(1, keepdim=True).clamp_min(1)
        averages = torch.where(valid, values, 0).sum(1, keepdim=True) / count
        left = values[:, :, None, :]
        right = values[:, None, :, :]
        ranks = ((right < left).float() + 0.5 * (right == left).float()) * valid[:, None, :, :]
        ranks = (ranks.sum(2) + 0.5) / count
        return torch.cat([torch.where(valid, values - averages, 0),
                          torch.where(valid, ranks, 0)], -1)

    def _encode_numeric(self, values):
        encoded = []
        for index, name in enumerate(self.bin_names):
            value = values[..., index, None]
            edges = getattr(self, name)
            if edges.numel() < 2:
                encoded.append(value)
            else:
                encoded.append(((value - edges[:-1]) / (edges[1:] - edges[:-1])).clamp(0, 1))
        return torch.cat(encoded, dim=-1)

    def _attention_mask(self, padding, memory_length):
        batch, length = padding.shape
        mask = torch.zeros((batch, length, length), dtype=torch.bool, device=padding.device)
        if not self.history_sees_candidates:
            mask[:, :memory_length, memory_length:] = True
        if not self.history_attention:
            mask[:, :memory_length, :memory_length] = True
            index = torch.arange(memory_length, device=padding.device)
            mask[:, index, index] = False
        if not self.candidate_attention:
            mask[:, memory_length:, memory_length:] = True
            index = torch.arange(memory_length, length, device=padding.device)
            mask[:, index, index] = False
        mask = mask | padding[:, None, :]
        # Padded queries attend the always-present user token, avoiding all-masked softmax.
        mask = mask.masked_fill(padding[:, :, None], True)
        mask[:, :, 0] = torch.where(padding, False, mask[:, :, 0])
        return mask.repeat_interleave(self.heads, dim=0)

    def forward(self, batch):
        cand = F.normalize(torch.nan_to_num(batch["c_emb"].float()), dim=-1)
        cand = cand.masked_fill(batch["c_missing"].bool()[..., None], 0)
        hist = F.normalize(torch.nan_to_num(batch["h_emb"].float()), dim=-1)
        hist = hist.masked_fill((batch["h_missing"].bool() | batch["h_pad"])[..., None], 0)
        user = F.normalize(torch.nan_to_num(batch["user"].float()), dim=-1)
        with torch.autocast(device_type=cand.device.type, enabled=False):
            numeric = self._numeric_values(batch, cand, user, hist)
        c_len = (~batch["c_pad"]).sum(1).clamp(max=300)
        h_len = (~batch["h_pad"]).sum(1).clamp(max=MAX_HISTORY)
        c_tokens = (self.item(cand) + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.missing(batch["c_missing"].long().clamp(0, 1))
                    + self.feed_length(c_len)[:, None] + self.numeric(self._encode_numeric(numeric))
                    + self.segment.weight[3])
        if self.tabular is not None:
            c_tokens = c_tokens + self.tabular(batch["tabular"].float())
        h_pad = batch["h_pad"]
        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        h_tokens = (self.item(hist) + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
                    + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
                    + self.recency(positions) + self.missing(batch["h_missing"].long().clamp(0, 1))
                    + self.segment.weight[2])
        u_token = self.user(user) + self.history_length(h_len) + self.segment.weight[0]
        sequence = torch.cat([u_token[:, None], h_tokens, c_tokens], 1)
        padding = torch.cat([h_pad.new_zeros((hist.shape[0], 1)), h_pad, batch["c_pad"]], 1)
        memory_length = 1 + h_tokens.shape[1]
        mask = self._attention_mask(padding, memory_length)
        for layer in self.layers:
            sequence = layer(sequence, src_mask=mask)
        candidates = self.norm(sequence[:, memory_length:])
        pooled = torch.cat([candidates, numeric[..., 5:9]], -1)
        return self.score(pooled).squeeze(-1)
```
