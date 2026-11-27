# Текущая архитектура трансформера H-058 (`MonoTransformerRanker`)

**Статус:** реализовано в коде (`main`, `f065194`; PR `#122`, `#123`, `#124`), обученные запуски H-058 ожидаются.

Этот документ фиксирует **фактическую** архитектуру, реализованную для гипотезы `H-058`:

- модель и признаки: [`src/avito_rank/nn/mono_transformer.py`](../src/avito_rank/nn/mono_transformer.py);
- нейроморфная память и астроцит: [`src/avito_rank/nn/neuromorphic.py`](../src/avito_rank/nn/neuromorphic.py);
- загрузчик и батчирование по бюджету внимания: [`src/avito_rank/nn/data.py`](../src/avito_rank/nn/data.py);
- цикл обучения, EMA и инференс: [`src/avito_rank/training/nn.py`](../src/avito_rank/training/nn.py);
- функции потерь: [`src/avito_rank/losses/listwise.py`](../src/avito_rank/losses/listwise.py);
- конфиги серии и инструкция кластера: `configs/E-20261125-mono-{raw,stm,astrocyte}/`, [`docs/cluster-h058.md`](cluster-h058.md).

> **Связь с ранним проектом [`docs/mono-transformer.md`](mono-transformer.md):** документ от 21.11.2026 описывал исходное предложение (`6 × 256`, обучаемые парные метрики `W_k`, смещения внимания `p(i, j)` и мягкую свёртку пар). Реализованная архитектура `arch="mono_neuromorphic"` использует другую схему сжатия истории (`NeuromorphicSTM` + опциональный астроцит + `top_k_events`), 26 скалярных/контекстных признаков с кусочно-линейным кодированием `ple16` и опциональный `TabularEncoder`.

---

## 1. Общая схема модели

На вход подаётся полная лента без сэмплинга кандидатов (`neg_per_feed=0`): пользователь `U`, история из `H <= 256` событий (в исходном порядке **newest-first**: индекс `0` — новейшее событие) и `N` кандидатов (`5 <= N <= 300`).

```text
Входы ленты:
  user [B, 128] (int8)
  history: h_emb [B, H, 128], h_category, h_type, h_source, h_missing, h_pad
  candidates: c_emb [B, N, 128], category, floats (f1..f5), c_missing, c_pad, (опц. tabular [B, N, T])
        │
        ├──► _numeric_values (FP32, L2-норм. векторы) ──► 26 признаков [B, N, 26]
        │                                                       │
        │                                                       ▼
        │                                             _encode_numeric (PLE-16) ──► Linear(numeric_width → d)
        │                                                                                 │
        ├──► Токен U: user(u) + history_length(h_len) + segment[0]                        │
        │                                                                                 ▼
        ├──► Токены C: item(cand) + category + missing + feed_length + numeric + segment[3] (+ TabularEncoder)
        │
        └──► Токены H: item(hist) + category + event_type + event_source + recency + missing
                │
                ├── если use_neuromorphic=False (mono-raw):
                │       H_tokens + segment[2]                              [B, H, d]
                │
                └── если use_neuromorphic=True (mono-stm / mono-astrocyte):
                        NeuromorphicSTM (скан oldest-first в FP32, опц. astrocyte)
                        ├── STM slots (S=8) + segment[1]                   [B, S, d]
                        └── top_k_events (K=8): event + proj(state)*(1+s) + segment[2]  [B, min(K, H), d]
                                │
                                ▼
Совместная последовательность:  [ U | Память M (H или S+K) | Кандидаты C ]
Маска внимания:                 U и M не видят C (при history_sees_candidates=False); C видят U + M + C
                                │
                                ▼
                    L × TransformerEncoderLayer (Pre-LN, FFN=4d, ReLU)
                                │
                                ▼
                    LayerNorm(sequence[:, memory_length:])   ──► h_c [B, N, d]
                                │
                                ▼
                    concat([h_c, to_user, best, mean, recent])           [B, N, d + 4]
                                │
                                ▼
                    MLP: Linear(d+4 → d) → GELU → Linear(d → 1)          ──► logits [B, N]
```

---

## 2. Представление входов и токенов

Все векторы `c_emb`, `h_emb` и `user` приводятся к `float32` и L2-нормируются (`F.normalize(..., dim=-1)`). Для строк с флагом отсутствия вектора (`c_missing`, `h_missing`) или паддингом (`h_pad`) эмбеддинг принудительно зануляется.

| Компонент | Слой / размерность | Как формируется |
|---|---|---|
| Общая проекция объекта | `Linear(128, d)` | Делится между `cand` (`C`) и `hist` (`H`) |
| Проекция пользователя | `Linear(128, d)` | От нормированного `user_embedding` |
| Категория | `Embedding(256, d)` | Индекс `(category_id + 128).clamp(0, 255)`, общий для `C` и `H` |
| Тип события | `Embedding(32, d)` | Только `H`, `h_type.clamp(0, 31)` |
| Источник события | `Embedding(32, d)` | Только `H`, `h_source.clamp(0, 31)` |
| Индекс давности (`recency`) | `Embedding(256, d)` | Позиция среди не-паддинг событий истории (`(~h_pad).cumsum(1) - 1`, `0` — новейшее) |
| Длина истории | `Embedding(257, d)` | `(~h_pad).sum(1).clamp(max=256)`, прибавляется к токену `U` |
| Размер ленты | `Embedding(301, d)` | `(~c_pad).sum(1).clamp(max=300)`, прибавляется к токенам `C` |
| Индикатор пропуска вектора | `Embedding(2, d)` | `c_missing` / `h_missing` (`0` или `1`), общий словарь |
| Сегмент | `Embedding(4, d)` | `0` — `U`, `1` — слоты `STM`, `2` — события `H` (raw или `top_k`), `3` — `C` |
| Табличная ветка (`TabularEncoder`) | Опц., `use_tabular=True` | `Sequential(Linear(2T, d), LayerNorm(d), GELU) -> Linear(d, d)` с **нулевой инициализацией** выхода |

Обработка входов `TabularEncoder`: значения `x` проходят преобразование $\text{sign}(x)\cdot\ln(1+|x|)$ (неконечные значения заменяются на `0`), после чего конкатенируются с бинарной маской пропуска `~isfinite(x)`. Нулевая инициализация выходного линейного слоя обеспечивает старт с той же функции ранжирования, что и у модели без табличной ветки. Для независимой воспроизводимости начальных весов основной ствол трансформера и опциональные ветки (`stm`, `tabular`) разделены через `torch.random.fork_rng(devices=[])`.

---

## 3. Числовые признаки и кусочно-линейное кодирование (`PLE-16`)

Блок `_numeric_values` всегда выполняется **вне autocast (в FP32)** и формирует ровно **26** признаков на каждого кандидата:

1. **`raw` (индексы `0..9`):**
   - `0..4`: `f1..f5` (`nan_to_num -> 0.0`);
   - `5`: `to_user = cos(cand, user)`;
   - `6`: `best = max_h cos(cand, hist)` по валидным событиям истории (`~h_pad & ~h_missing`, иначе `0`);
   - `7`: `mean = mean_h cos(cand, hist)` по валидным событиям истории;
   - `8`: `recent = max_h cos(cand, hist)` среди `16` новейших не-паддинг событий (`(~h_pad).cumsum(1) <= 16`);
   - `9`: `same_category` — число не-паддинг событий истории с совпадающей категорией при условии `category >= 0`.
2. **Внутриленточный контекст `relative` (индексы `10..23`):** для первых `7` признаков (`f1..f5`, `to_user`, `best`) по всем валидным кандидатам ленты вычисляются:
   - `10..16`: отклонение от среднего по ленте (`x - mean`);
   - `17..23`: нормированный средний ранг внутри ленты:
     $$\text{rank}(i) = \frac{\sum_{j \in V} \mathbb{I}[x_j < x_i] + 0.5 \cdot \sum_{j \in V} \mathbb{I}[x_j = x_i] + 0.5}{|V|}$$
   Для `f1..f5` маска валидности $V$ — `~c_pad`; для `to_user` дополнительно требуются валидный вектор кандидата и ненулевой вектор пользователя; для `best` — валидный вектор кандидата и хотя бы одно валидное событие истории. Невалидные позиции зануляются.
3. **Флаги наличия пары (индексы `24..25`):** `valid_user`, `valid_hist` (`0.0` или `1.0`).

**Кодирование (`_encode_numeric`):** границы корзин (`numeric_bins`, буферы `numeric_edges_0..25`) оцениваются до обучения функцией `fit_numeric_bins` по `8` случайным шардам `train` (до `128` лент с шарда) через `17` квантилей `linspace(0, 1, 17)` с удалением дубликатов (`torch.unique`). Каждое значение кодируется по всем интервалам признака $[e_m, e_{m+1}]$ формулой линейной интерполяции с обрезкой:
$$\text{clamp}\!\left(\frac{v - e_m}{e_{m+1} - e_m},\, 0,\, 1\right)$$
При включении `numeric="raw"` границы пусты и признаки передаются как `26` скаляров; при `numeric="ple16"` итоговая ширина зависит от числа уникальных квантильных интервалов (максимум `26 × 16 = 416` входов), проецируемых линейным слоем `self.numeric` в размерность `d`.

---

## 4. Нейроморфная память (`NeuromorphicSTM`) и астроцитарная модуляция

Когда `use_neuromorphic=True`, до передачи в трансформер последовательность `h_tokens` обрабатывается рекуррентным блоком `NeuromorphicSTM`.

### Ключевые инварианты

- **Хронологический порядок:** в батче события лежат *newest-first*, поэтому цикл идёт в обратном направлении `for index in range(length - 1, -1, -1)` — **от старых событий к новым**.
- **Точность FP32:** весь скан идёт внутри `torch.autocast(..., enabled=False)` во избежание потери точности `bf16` при накоплении состояний и порогов.
- **Инвариантность к паддингу:** на позициях `padding=True` все динамические переменные (`state`, `resource`, `utilization`, `spike`, `astro`) замораживаются через `torch.where(valid, ...)`, а пуллинг не учитывает masked-шаги.

### Динамика на одном временном шаге (от старого к новому)

Предварительно для всей истории вычисляются входной ток $D_t = W_{in} h_t + b_{in}$ и затухание мембраны с зависимостью от входа $\beta_t = \sigma(\text{log\_tau\_base} + W_\beta h_t + b_\beta)$, где $\text{log\_tau\_base}$ инициализируется логарифмической сеткой затуханий от `0.5` до `0.99` по каналам, а $W_\beta, b_\beta$ инициализируются нулями.

1. **Кратковременная синаптическая пластичность (Tsodyks–Markram):**
   - Фасилитация использования:
     $$u_t^+ = u_{t-1} + d_f (u_{base} - u_{t-1}), \qquad u_t^{eff} = u_t^+ + u_{base}(1 - u_t^+)$$
   - Восстановление ресурса:
     $$x_t^+ = x_{t-1} + r_d (1 - x_{t-1})$$
   - Передаваемый ток и истощение ресурса:
     $$c_t = u_t^{eff} \cdot x_t^+ \cdot D_t, \qquad x_t = x_t^+ (1 - u_t^{eff})$$
   Здесь обучаемые поканальные параметры инициализированы как $\text{logit\_recovery}=-2.0$, $\text{logit\_facilitation\_decay}=-2.0$, $\text{logit\_utilization}=-1.0$.

2. **Медленное астроцитарное состояние (`use_astrocyte=True`):**
   - Сначала передача **текущего** события модулируется **предыдущим** состоянием астроцита $a_{t-1} \in [0, 1]^{B \times 1}$:
     $$c_t \leftarrow c_t \cdot \left(1 + \tanh(\alpha_{astro}) \cdot a_{t-1}\right)$$
   - Затем (для валидных шагов) астроцит обновляется медленным экспоненциальным скользящим средним активности тока:
     $$a_t = \rho_{astro} \cdot a_{t-1} + (1 - \rho_{astro}) \cdot \tanh\!\left(\text{mean}_d |D_t|\right)$$
   - Параметры: $\rho_{astro} = \sigma(\text{astro\_logit\_decay})$ (`init = 3.0`, то есть $\rho_{astro} \approx 0.9526$) и скаляр усиления $\alpha_{astro} = \text{astro\_strength}$ (`init = 0.0`). При инициализации `use_astrocyte=True` математически тождественен обычному `NeuromorphicSTM`.

3. **Мембрана, мягкий сброс и спайк с суррогатным градиентом:**
   $$v_t = \beta_t \odot v_{t-1} + (1 - \beta_t) \odot c_t - \begin{cases}\kappa \cdot s_{t-1} \odot \theta, & \text{если } \text{soft\_reset=True} \\ 0, & \text{иначе}\end{cases}$$
   $$s_t = \mathbb{I}[v_t - \theta \ge 0], \qquad \frac{\partial s_t}{\partial z} = \frac{1}{(1 + |z|)^2} \quad (\text{SpikeFn})$$
   где $\theta = \exp(\text{log\_threshold})$ (`init = -1.0`), а $\kappa = \text{reset\_scale}$ (`init = 0.1`).

4. **Выходные токены памяти:**
   - Взвешенное спайками среднее мембранного состояния:
     $$\text{pooled} = \frac{\sum_{t \in \text{valid}} (1 + s_t) \odot v_t}{\max(1, \sum_{t \in \text{valid}} 1)}$$
   - **Слоты памяти (`stm_slots = 8`):** линейная проекция `3d -> S·d` от конкатенации `[state_last, pooled, utilization_last * resource_last]` → токены с сегментом `1` (без паддинга даже для пустой истории).
   - **Топ-K событий (`top_k_events = 8`):** по значимости $\text{mean}_d |v_t|$ через `argsort(descending=True, stable=True)` выбираются до `K` событий (при равенстве приоритет у более нового события). Выходные токены: $h_{\text{sel}} + W_{\text{ev}} v_{\text{sel}} \odot (1 + s_{\text{sel}})$ с сегментом `2`.

---

## 5. Трансформер, маска внимания и выходная голова

Собранная последовательность имеет длину `1 + memory_length_rest + N` (где блок памяти `memory_length` равен `1 + H` при `use_neuromorphic=False` или `1 + stm_slots + min(K, H)` при `use_neuromorphic=True`).

- **Слои:** `L` блоков `nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width, dropout=dropout, batch_first=True, norm_first=True)` (используется стандартная активация PyTorch `ReLU` и Pre-LN), после чего к токенам кандидатов применяется `nn.LayerNorm(width)`.
- **Маска внимания (`_attention_mask`):** бинарная маска `[B, L_seq, L_seq]` повторяется на каждую голову (`repeat_interleave(heads, dim=0)`, `True` = заблокировано):
  - `history_sees_candidates=False` (по умолчанию): токены `[U | M]` не видят кандидатов `C` (`mask[:, :memory_length, memory_length:] = True`), чтобы представление пользователя и истории не зависело от сдвига состава кандидатов;
  - `history_attention=True` (`False` оставляет в памяти только self-loop на диагонали);
  - `candidate_attention=True` (`False` оставляет среди кандидатов только диагональ);
  - все key-позиции с паддингом маскируются; для query-позиций с паддингом закрываются все ключи **кроме нулевого токена `[U]`** (`mask[:, :, 0] = False` на паддинге), что гарантирует отсутствие all-masked строк в softmax и `NaN` в градиентах.
- **Выходная голова (`self.score`):** к выходу трансформера по кандидатам добавляется skip-соединение из 4 прямых косинусных признаков `numeric[..., 5:9]` (`to_user`, `best`, `mean`, `recent`), затем `Linear(width + 4, width) → GELU → Linear(width, 1)`. Позиционные эмбеддинги у кандидатов отсутствуют — модель перестановочно эквивариантна по кандидатам.

---

## 6. Сравнение с декодером `NNRanker` (H-006 / H-063)

| Параметр / механизм | `arch="decoder"` (`NNRanker`, H-006) | `arch="mono_neuromorphic"` (`MonoTransformerRanker`, H-058) |
|---|---|---|
| Стек и внимание | `TransformerDecoderLayer`: cross-attention от `C` к `[U \| H]`; события `H` между собой не взаимодействуют | Один стек `TransformerEncoderLayer` над `[U \| Память \| C]` с управляемой блочной маской |
| `FFN` в блоке трансформера | `2 * width` | `4 * width` |
| Кодирование истории | Сырые токены событий `H` (`history` + `type` + `source` + `recency`) | Сырые токены (`raw`) **или** `NeuromorphicSTM` (слоты + `top_k`) **+ опц. астроцит** |
| Числовые входы кандидата | `f1..f5` + 4 косинуса (9 скаляров) | `26` признаков (сырые, косинусы, `same_category`, `_dm`, `_rk`, флаги) + `PLE-16` |
| Табличные фичи (`it_*`, `cf_*`) | Запрещены (`ValueError`) | Опциональный `TabularEncoder` с `validate_tabular_config` |
| Обрезка длинных историй | Нет по умолчанию | Поддержка `nn.train_cap_t1` (только train, без изменения `val`) |
| Батчирование | Фиксированный `batch_feeds` | Сортировка по `(hist // 32, c_len)` + микробатчи по `attention_budget` |
| Оптимизатор и LR | `AdamW`, стандартный `weight_decay`, один `decay` для всех весов | `AdamW` (`betas=(0.9, 0.98)`), `weight_decay=0` для 1D-параметров и `Embedding.weight` |
| Чекпоинт и оценка val | Лучший шаг по val NDCG; val в `bfloat16` при `amp=True` | EMA (`0.9995`), сохранение **последнего** шага (`keep_last=True`), val и `predict_nn` строго в **FP32** |
| `modality_dropout` (H-063) | Поддерживается | Запрещён (`ValueError`) |

---

## 7. Пайплайн обучения и текущие конфиги H-058

### Поток обучения (`src/avito_rank/training/nn.py`)

- **Ограничения режима `mono_neuromorphic`:** обязательны полные ленты (`neg_per_feed=0`) и одна голова скоринга (`multitask=False`).
- **Лосс:** `listwise_softmax` (`ListwiseSoftmax`: кросс-энтропия между `softmax(logits)` и нормированным распределением `target` по не-паддинг кандидатам ленты).
- **Микробатчинг (`feed_batches`):** ленты внутри шарда сортируются функцией `group_by_lengths` по корзинам длины истории (`history // 32`) и числу кандидатов, затем набираются в микробатчи так, чтобы выполнялось `(B_micro) · (1 + max_C + max_H)^2 <= attention_budget` (по умолчанию `1_000_000`) и `B_micro <= batch_feeds` (кроме одиночной ленты при `B_micro = 1`, если уже `(1 + c + h)^2 > attention_budget`). Взвешивание микробатчей при накоплении градиента пропорционально числу лент (для listwise-лоссов) или числу строк (для `bce`).
- **Расписание LR:** линейный warmup (`warmup` шагов) + косинусное затухание до `5%` от пикового `lr`; клиппинг нормы градиента `grad_clip=1.0`.
- **Инференс:** `score_block` для `mono_neuromorphic` всегда отключает `autocast` (`eval_amp=False`) и оценивает веса `ema.module`.

### Кодовые дефолты vs фактические конфиги серии `E-20261125-mono-*`

В `training/nn.py` заданы общие дефолты `MONO_DEFAULTS = dict(width=192, layers=4, heads=8, lr=5e-4, weight_decay=0.05, warmup=3000, attention_budget=1_000_000)` и `MONO_ONLY_DEFAULTS` (`stm_slots=8, top_k_events=8, soft_reset=True, history_sees_candidates=False, history_attention=True, use_tabular=False, numeric="ple16", ema=0.9995, betas=(0.9, 0.98)`).

Однако текущий базовый конфиг [`E-20261125-mono-raw/config.py`](../configs/E-20261125-mono-raw/config.py) наследует [`E-20261114-nn-history/config.py`](../configs/E-20261114-nn-history/config.py), поэтому явно переопределённые в родителе `width=128`, `layers=2`, `heads=4`, `lr=1e-3`, `weight_decay=1e-4` замещают `MONO_DEFAULTS` во всей текущей тройке экспериментов (`seed=42`, `5 000` шагов, `eval_every=2500`, `batch_feeds=16`, `eval_batch_feeds=16`, `warmup=500`, `train_files=0`, `workers=4`, `use_tabular=False`):

| Вариант / конфиг | `width / L / H` | `use_neuromorphic` | `use_astrocyte` | Параметры (при макс. 16 PLE-бинах)* | Отличие |
|---|---|---|---|---:|---|
| [`E-20261125-mono-raw`](../configs/E-20261125-mono-raw/config.py) | `128 / 2 / 4` | `False` | `False` | `646 273` (`numeric = 53 376`) | Контроль: все события `H` напрямую как токены |
| [`E-20261125-mono-stm`](../configs/E-20261125-mono-stm/config.py) | `128 / 2 / 4` | `True` (`8` слотов + `8` top-k) | `False` | `1 090 690` (`stm = 444 417`) | История сжимается `NeuromorphicSTM` |
| [`E-20261125-mono-astrocyte`](../configs/E-20261125-mono-astrocyte/config.py) | `128 / 2 / 4` | `True` (`8` слотов + `8` top-k) | `True` | `1 090 692` (`stm = 444 419`, `+2` скаляра) | Добавлено медленное состояние `astro` |
| Конфиг уровня `MONO_DEFAULTS` + `STM` | `192 / 4 / 8` | `True` | `False` | `3 164 738` (`stm = 998 401`) | Для ориентира при масштабировании (`tabular` из `14` колонок добавляет `43 008`) |

\* Точный размер слоя `self.numeric` зависит от фактического числа уникальных квантильных интервалов после `fit_numeric_bins` (для бинарных флагов `valid_user`/`valid_hist` интервал один; оценка выше приведена для полных 16 интервалов на каждый из 26 признаков).
