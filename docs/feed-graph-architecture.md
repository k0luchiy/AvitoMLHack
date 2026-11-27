# Графовая сеть и графовые методы в AvitoMLHack (`FeedGraphRanker` + `gd1`)

**Статус:** реализовано и подтверждено на `main` (`5e5b39c`, 28.11.2026).  
**Лучший одиночный граф (`H-065`, 500k):** `val NDCG = 0.38368` (`E-20261127-nn-feed-graph-500k`).  
**Лучший бленд (`H-076`, 0.5×`blend-top3` + 0.5×`fg500k`):** **`val NDCG = 0.38527`** (`+0.00351` к `0.38176`, 95% CI `[+0.00209, +0.00494]`).  
**Stage2 OOF поверх бленда:** `0.38626` (`+0.00099`, 95% CI `[−0.00004, +0.00190]`, `inconclusive`).

Связанные файлы репозитория:
- графовая нейросеть (`GNN-2`): [`src/avito_rank/nn/feed_graph.py`](../src/avito_rank/nn/feed_graph.py);
- пайплайн обучения и инференса: [`src/avito_rank/training/nn.py`](../src/avito_rank/training/nn.py), [`src/avito_rank/nn/data.py`](../src/avito_rank/nn/data.py);
- тесты графовой сети: [`tests/test_feed_graph.py`](../tests/test_feed_graph.py);
- 2-hop графовая диффузия признаков (`H-063`): [`src/avito_rank/features/gd1.py`](../src/avito_rank/features/gd1.py), [`tools/build_gd1.py`](../tools/build_gd1.py), [`tools/build_gd1_cache.py`](../tools/build_gd1_cache.py), [`tests/test_gd1.py`](../tests/test_gd1.py);
- стратегия и дорожная карта: [`docs/neural-graph-strategy.md`](neural-graph-strategy.md), [`docs/dnn-gnn-roadmap.md`](dnn-gnn-roadmap.md);
- конфиги и отчёты: `configs/E-20261125-nn-feed-graph*`, `configs/E-20261127-*-feedgraph*`, `configs/E-20261128-*`, `configs/E-20261125-lgb-gd1`.

---

## 1. Почему `FeedGraphRanker` стал прорывом

До `FeedGraphRanker` все семейства моделей упирались в разрыв между источниками сигнала:

| Семейство | Solo `val NDCG` | Spearman с `blend-top3` | Что видит | Ограничение |
|---|---:|---:|---|---|
| GBDT (`blend-top3`) | 0.37954 | 1.000 | табличные агрегаты, `it_*`, `cf1` | не видит сырые 128-d векторы и саму историю |
| `TabM + PLE` (`H-064`) | 0.37507 | 0.937 | те же табличные колонки | слабее и сильно коррелирует с GBDT (`−0.00121` в смеси) |
| `Decoder` / `Mono` / `STM` / `Astro` | 0.3619–0.3646 | 0.865–0.883 | сырые эмбеддинги и историю | без `it_*`/`cf_*` потолок ~0.365 |
| **`FeedGraphRanker` (100k)** | **0.37867** | **0.874** | **гетерогенный граф `U/H/C/Cat` + `it_*`/`cf_*`** | на 100k уступал GBDT на лентах `101–300` |
| **`FeedGraphRanker` (500k)** | **0.38368** | — | то же, плато на 325k шагов | просадка только на `history = 0` (`0.3587`) |

Главный эффект: на 46.5% кандидатов `test` объявления новые (cold start), но `FeedGraphRanker` полностью **индуктивен** — строит узлы только из контентных 128-d векторов, категориальных кодов, `f1..f5` и табличных фич (`it_*`, `cf_*`), **никогда не используя `item_id` или `user_id` как обучаемые эмбеддинги**.

---

## 2. Архитектура `FeedGraphRanker` (`src/avito_rank/nn/feed_graph.py`)

Для каждой ленты строится один **гетерогенный граф** из 4 типов узлов (`N_TYPES = 4`):

```text
Узлы ленты:
  [0]        USER      (1 узел)     : user(u) + history_length(h_count) + type_emb[0]
  [1..H]     HISTORY   (до 256)     : item(h_emb) + category(h_cat+128) + event_type + event_source
                                      + recency(pos) + h_missing + type_emb[1]
  [1+H..+N]  CANDIDATE (5..300)     : item(c_emb) + category(cat+128) + c_missing + floats(f1..f5)
                                      + feed_length(c_count) + tabular(14) + type_emb[2]
  [+N..+54]  CATEGORY  (54 слота)   : cat_token[0..53] + type_emb[3]  (активны только категории ленты)
        │
        ▼
L × GraphLayer (Pre-LN Transformer-like Message Passing):
  scores[h, i, j] = (q_{h,i} · k_{h,j}) / sqrt(d_h)
                    + bias_cos[h] * cos(v_i, v_j)
                    + bias_cat[h] * same_category(i, j)
  маска: (~allowed) | padding_key
  веса:  softmax(scores)   или при pointwise=True: silu(scores) / sum(silu(scores))
  FFN:   Linear(d → 2d) → GELU → Dropout → Linear(2d → d)
        │
        ▼
LayerNorm(x[:, candidates]) → MLP(Linear(d → d) → GELU → Linear(d → 1)) → logits [B, N]
```

### 2.1. Типы узлов и нормализация геометрии

- Эмбеддинги `c_emb`, `h_emb`, `user` приводятся к `float32` и L2-нормируются (`F.normalize(..., dim=-1)`). Для пропущенных (`*_missing`) или паддинговых (`h_pad`) позиций вектор строго зануляется.
- `c_tokens` и `h_tokens` разделяют общие веса `self.item = Linear(128, width)`, `self.category = Embedding(256, width)` (сдвиг `category_id + 128`) и `self.missing = Embedding(2, width)`.
- Узлы `CATEGORY` (фиксированный словарь `N_CATEGORIES = 54`, коды `0..53`): в батч добавляются все 54 слота, но в `node_mask` активны (`cat_present = (h_hot.sum(1) + c_hot.sum(1)) > 0`) только реально присутствующие в текущей ленте категории (из истории или кандидатов). Их 128-d контентный вектор при расчёте `cos` равен нулю.

### 2.2. Типизированная матрица рёбер (`allowed`) и отсутствие утечки в историю

Направленная матрица `rule[i, j]` задаёт, от каких типов узлов `j` узел-приёмник `i` может принимать сообщения (`allowed = rule[node_type[:, :, None], node_type[:, None, :]]`):

| Получатель `i` \ Источник `j` | `USER (0)` | `HISTORY (1)` | `CANDIDATE (2)` | `CATEGORY (3)` |
|---|:---:|:---:|:---:|:---:|
| **`USER (0)`** | `True` | `True` | `False` | `False` |
| **`HISTORY (1)`** | `True` | `True` | `False` | `False` |
| **`CANDIDATE (2)`** | `True` | `True` | `True`\* | `True` |
| **`CATEGORY (3)`** | `False` | `True` | `True` | `True` |

- К матрице всегда добавляется диагональ (`allowed = allowed | eye`): даже паддинговый или изолированный узел всегда видит сам себя, что защищает `softmax` от полностью замаскированной строки (`NaN`).
- \* При `candidate_attention=False` отключаются рёбра `CANDIDATE → CANDIDATE` (кроме self-loop).
- **Важное свойство маски:** ни `USER`, ни `HISTORY` не читают узлы `CANDIDATE` напрямую (хотя косвенно с 2+ слоёв узел `CATEGORY` агрегирует и `H`, и `C`, а затем передаёт в `C` и `Cat`, тогда как `U`/`H` по-прежнему читают только `U`/`H`). Все модели в `FeedGraphRanker` строго **перестановочно эквивариантны по кандидатам** (проверяется тестом в `tests/test_feed_graph.py`).

### 2.3. Парный edge-bias в `GraphLayer`

По всем `1 + H + N + 54` узлам заранее вычисляются две попарные матрицы `[B, L_nodes, L_nodes]`:
1. **`cos = emb @ emb.transpose(-1, -2)`** — косинусная близость между нормированными 128-d векторами пары `(user, hist, cand)` (для узлов `CATEGORY` равна `0`).
2. **`same = one_hot @ one_hot.transpose(-1, -2)`** — индикатор совпадения категории `0..53` по one-hot векторам для `HISTORY`, `CANDIDATE` и `CATEGORY` (для `USER` равна `0`). Обратить внимание: `category.clamp(0, 53)` внутри `_one_hot` ставит неизвестным/отрицательным категориям индекс `0`, если у валидного узла код `< 0`.

В каждом `GraphLayer` к сырым attention-логитам прибавляется по-головное смещение:
$$\text{scores} \leftarrow \text{scores} + \text{bias\_cos}_{[h]} \cdot \cos + \text{bias\_cat}_{[h]} \cdot \text{same}$$
Оба параметра `bias_cos` и `bias_cat` (`shape=[heads]`) инициализированы нулями. Маска недопустимых и паддинговых ключей `(~allowed) | padding_key` заполняется `-1e9`.

### 2.4. Табличная ветка: v1 (`tabular_norm="none"`) vs v2 (`tabular_norm="log1p"`)

При `use_tabular=True` (используется во всех запусках `FeedGraphRanker`) на вход кандидатов подаётся `14` коллаборативных колонок (`MONO_TABULAR_COLUMNS`):
- `it_n`, `it_pos`, `it_ctr`, `it_pos_mean`, `it_top10` (train-only статистики объявлений до `2026-09-15`);
- `cf_sum`, `cf_rec`, `cf_max`, `cf_nh`, `cf_own` (co-visitation кэш `cf1`, пары до `2026-09-15`);
- `cf_sum_dm`, `cf_sum_rk`, `cf_max_dm`, `cf_max_rk` (отклонение от среднего и нормированный ранг внутри полной ленты).

Реализации ветки:
- **v1 (`tabular_norm="none"`, 603 033 параметров, в т.ч. `tabular = 1 920`):**  
  сырой линейный слой `nn.Linear(14, width)` после `nan_to_num -> 0.0`. Недостаток: ненормированные тяжёлые хвосты (`it_n` до `10^5+`, `cf_sum` до `10^3+`, `it_pos_mean` до `300`) на одном слое с `cf_*_rk ∈ [0, 1]` и отсутствие явного отличия `NaN` от нуля.
- **v2 (`tabular_norm="log1p"`, 621 593 параметров, в т.ч. `tabular = 20 480`, коммит `9ff5fcd`):**  
  класс `TabularEncoder`:
  1. бинарная маска `missing = ~torch.isfinite(values)`;
  2. `values = sign(values) * log1p(|values|)` (с заменой `NaN/Inf -> 0.0`);
  3. конкатенация `[values, missing.float()]` (`2T = 28` каналов) → `Linear(2T, width) → LayerNorm(width) → GELU → Linear(width, width)`;
  4. **выходной слой `Linear(width, width)` инициализирован нулями** (`nn.init.zeros_`), поэтому v2 на первом шаге стартует строго с тех же предсказаний, что и чисто контентный граф.

---

## 3. Пайплайн обучения и отличия от `MonoTransformerRanker` / `NNRanker`

Конфигурация в `src/avito_rank/training/nn.py`:
- `GRAPH_DEFAULTS = dict(width=128, layers=3, heads=4, dropout=0.1, pointwise=False, tabular_norm="none", attention_budget=1_000_000)`
- `GRAPH_KEYS = ("width", "layers", "heads", "dropout", "pointwise", "candidate_attention", "tabular_features", "tabular_norm")`
- Требует полных лент (`neg_per_feed=0`), одной головы скоринга (`multitask=False`) и запрещает `modality_dropout`.
- В текущих конфигах (`_base_ = ["../E-20261124-nn-listwise-full/config.py"]`): `loss="listwise_softmax"`, `batch_feeds=32`, `eval_batch_feeds=128`, `lr=1e-3`, `weight_decay=1e-4`, `warmup=1000`, `grad_clip=1.0`, `train_cap_t1=105`, `workers=4`, `amp=True`, хук `early_stopping(patience=5)`, окно данных `data.train_from="2026-09-17"`, `item_stats_until="2026-09-15"`, `extra_feature_versions=["cf1"]`.

Важные детали реализации `training/nn.py` для `arch="feed_graph"`:
1. **`attention_budget` сейчас фактически отключён для графа:** в `train_nn` стоит `budget = params["attention_budget"] if mono else None`, поэтому `TrainFeeds` и `score_block` вызывают `feed_batches(..., attention_budget=None)` с фиксированным `batch_feeds=32` / `eval_batch_feeds=128`, а весь `val` грузится одним `FeedBlock`.
2. **Точность вычислений:** шаг обучения идёт с `torch.autocast(..., dtype=torch.bfloat16, enabled=amp)`, а валидация и `predict_nn` выполняются **строго в FP32** (`eval_amp = False`).
3. **Оптимизатор и отбор чекпоинта:** для `feed_graph` `mono=False`, поэтому используется стандартный `AdamW(lr, weight_decay)` (без отключения weight decay на `Embedding`/1D и с дефолтными `betas`), без `EMA` (`ema=None`), а сохраняется **лучший шаг по `val NDCG`** (`keep_last=False`).
4. **Кэш фич в `nn/data.py`:** сопоставление сырых имён шардов (`part-*.parquet`) с нумерованными кэшами `0000.parquet` по позиции шарда в сплите (`shard_index`) + `_deduplicate_cache` для схлопывания точных дубликатов ключей `(feed_id, item_id)`.

---

## 4. Серия экспериментов `Feed-Graph` и результаты (полный val, 14 423 ленты)

| Эксперимент | Параметры / отличие | Лучший шаг / бюджет | `val NDCG` | `NDCG@30` | Δ к базе (95% CI) | Статус |
|---|---|---:|---:|---:|---|---|
| `E-20261125-nn-feed-graph` | `v1`, `w=128, L=3, H=4`, 603k params | `5 000 / 6 000` (802 с) | 0.34916 | 0.28430 | −0.03023 vs `lgb-covis-full` | `inconclusive` (мало шагов) |
| `E-20261125-nn-feed-graph-30k` | бюджет `30k` (1 642 с) | `30 000 / 30 000` | 0.36925 | 0.31003 | +0.02009 [+0.01780, +0.02244] vs `6k` | `inconclusive` (нет плато) |
| `E-20261127-nn-feed-graph-100k` | бюджет `100k` (5 387 с) | `100 000 / 100 000` | 0.37867 | 0.32230 | +0.00942 [+0.00745, +0.01141] vs `30k` | **`accepted`** |
| `E-20261127-nn-feed-graph-200k` | бюджет `200k` (17 061 с) | `140 000 / 200 000` | 0.38105 | 0.32520 | +0.00238 [+0.00059, +0.00398] vs `100k` | **`accepted`** |
| **`E-20261127-nn-feed-graph-500k`** | бюджет `500k` (30 246 с) | **`325 000 / 500 000`** | **0.38368** | **0.32848** | **+0.00501 [+0.00295, +0.00702] vs `100k`** | **`accepted`** (плато, stop `450k`) |
| `E-20261127-blend-top3-feedgraph100k` | `0.8 × blend-top3 + 0.2 × fg100k` | — | 0.38176 | 0.32676 | +0.00222 [+0.00127, +0.00314] vs `blend-top3` | **`accepted`** |
| **`E-20261128-blend-top3-feedgraph500k`** | **`0.5 × blend-top3 + 0.5 × fg500k`** | — | **0.38527** | **0.33093** | **+0.00351 [+0.00209, +0.00494] vs `fg100k blend`** | **`accepted`** |
| `E-20261128-stage2-blend-fg500k` | 5-fold OOF `Stage2` (400 раундов) | `60` (371 с, stop `180`) | 0.38626 | 0.33213 | +0.00099 [−0.00004, +0.00190] vs `fg500k blend` | `inconclusive` (p=0.032) |
| `E-20261128-nn-feed-graph-v2-tabnorm` | `v2`, `tabular_norm="log1p"`, 621.6k params | `300 000` (план) | — | — | к `fg500k` (0.38368) | `draft` |

### Разбор по срезам (из `README.md` и `docs/neural-graph-strategy.md`)

- **Сравнение срезов `fg500k` (`0.38368`) и бленда `0.5/0.5` (`0.38527`):**

| Срез | Корзина (лент) | `fg100k` | `fg500k` | `blend fg500k` (0.5/0.5) | `stage2 fg500k` |
|---|---|---:|---:|---:|---:|
| `feed_size` | `5-20` (2693) | 0.5779 | 0.5831 | 0.5836 | 0.5849 |
| `feed_size` | `21-50` (3286) | 0.4212 | 0.4276 | 0.4280 | 0.4285 |
| `feed_size` | `51-100` (3138) | 0.3410 | 0.3451 | 0.3451 | 0.3475 |
| `feed_size` | `101-300` (5306) | 0.2735 | 0.2781 | 0.2819 | 0.2822 |
| `history` | `0` (194) | 0.3872 | 0.3587 | 0.3606 | 0.3601 |
| `history` | `1-63` (1760) | 0.3897 | 0.3951 | 0.3964 | 0.3995 |
| `history` | `64-255` (8293) | 0.3799 | 0.3858 | 0.3881 | 0.3889 |
| `history` | `256` (4176) | 0.3713 | 0.3759 | 0.3761 | 0.3767 |
| `n_pos_bin` | `1` (10742) | 0.3740 | 0.3796 | 0.3811 | 0.3820 |
| `n_pos_bin` | `4+` (738) | 0.4484 | 0.4507 | 0.4521 | 0.4519 |

- **Главный вывод по динамике 100k → 500k (`docs/neural-graph-strategy.md`):**
  - На 100k граф опережал `lgb-covis-full` на малых лентах (`5-20`: `+0.00380`), на `history 0` (`+0.01114`) и на `history 256` (`+0.00241`), но проигрывал `-0.00372` на крупных лентах `101-300`.
  - К 500k граф сравнялся с `blend-top3` на `101-300` (`0.00000`), резко вырос на малых/средних лентах и непустых историях (`5-20` `+0.00676`, `21-50` `+0.00786`, `history 256` `+0.00698`), но просел на `history 0` (`−0.01300` к `blend-top3`). Смесь `0.5/0.5` удерживает положительный прирост во всех срезах.

---

## 5. Вектор развития графовой сети (`H-073`, `H-074`)

1. **`H-073` — `Feed-Graph v2` (по одному фактору на эксперимент):**
   - **Фактор 1 (реализован, ждёт запуска):** `tabular_norm="log1p"` (`E-20261128-nn-feed-graph-v2-tabnorm`, 300k шагов) + в дальнейшем расширение `tabular_columns` контекстными признаками (`it_*_rk/dm`, `f1..f5_rk/dm`).
   - **Фактор 2 (есть в коде, не запускался):** `pointwise=True` (SiLU-внимание вместо `softmax`) против размытия весов на лентах `101–300` (до 611 узлов в графе).
   - **Фактор 3 (масштабирование):** `width=256, layers=4, heads=8` (`2 622 273` параметров при `log1p` на 14 колонках).
   - *Инженерное замечание:* при увеличении ширины/длины графа для v2 стоит включить `attention_budget` и в ветке `graph` (`budget = params["attention_budget"] if full else None` в `training/nn.py`), так как сейчас он включается только при `mono=True`.
2. **`H-074` — двухфазный `pretrain → finetune`:**
   - Сейчас окно `17–19.09` содержит только `758 764` лент (`24%` train), и 500k шагов (~14.26M лент) прогоняют их около 19–21 раз.
   - Идея: обучить контентный бэкбон графа на `2 392 444` реальных лентах до `2026-09-17` (`train_until="2026-09-17"`, с нулевой/отключённой `it_*`/`cf_*` веткой), затем дообучить на `17–19.09` с подключённой `TabularEncoder`. Требует добавления `init_weights` в `training/nn.py`.

---

## 6. Вторая графовая часть проекта: 2-hop графовая диффузия `gd1` (`H-063`)

В [`src/avito_rank/features/gd1.py`](../src/avito_rank/features/gd1.py) реализована контентно-инициализированная диффузия по двудольному графу `user–item` из train-историй (не нейросеть, а разреженная линейная алгебра для генерации признаков cold-start):
- Из таблицы пар `covis` (`A_hat[u, i] = 1 / deg(u)`) и матрицы контентных векторов train `E0` (`float16`, только известные train-товары):
  $$U_1 = \hat{A} E_0, \qquad E_1 = D_I^{-1} \hat{A}^\top U_1$$
- $E_{1,i}$ — усреднённый контентный профиль товаров, которые смотрели зрители товара $i$ (2-hop окрестность).
- На каждую пару `(feed_id, item_id)` считаются **10 признаков (`COLUMNS`):**
  - `gd1_ch_max`, `gd1_ch_mean`, `gd1_ch_top5`: $\cos(e_{0,c}, E_{1,h})$ — мост от **холодного кандидата** $c$ к 2-hop окрестности истории $h$;
  - `gd1_hc_max`, `gd1_hc_mean`: $\cos(E_{1,c}, e_{0,h})$;
  - `gd1_cc_max`, `gd1_cc_mean`: $\cos(E_{1,c}, E_{1,h})$;
  - `gd1_cu_cos`: $\cos(E_{1,c}, u)$;
  - `gd1_shift_cos`, `gd1_shift_norm`: $\cos(e_{0,c}, E_{1,c})$ и $\|E_{1,c} - e_{0,c}\|_2$.
- Holdout-правило как у `cf1`: `E1_until` для train `>= 2026-09-17`, `E1_full` для `val`/`test`. Конфиг `E-20261125-lgb-gd1` оформлен в статусе `draft` (ждёт прохождения score-add гейта на кластере).

---

## 7. Полный исходный код `src/avito_rank/nn/feed_graph.py`

```python
"""Heterogeneous feed graph ranker (GNN-2).

One graph per feed: a user node, up to 256 history nodes, up to 300 candidate nodes and
one node per category present in the feed. Edges are typed by node types
(U/H -> U/H, C -> everything, Cat -> H/C/Cat); attention logits get a learned edge bias
from cos(node_i, node_j) and same-category. Everything is inductive: nodes are built from
content vectors and categorical codes, never from item/user IDs.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .data import FLOATS, MAX_HISTORY
from .model import N_CATEGORY, N_SOURCE, N_TYPE

USER, HISTORY, CANDIDATE, CATEGORY = 0, 1, 2, 3
N_TYPES = 4
N_CATEGORIES = 54  # category ids 0..53


class TabularEncoder(nn.Module):
    """Signed log1p + explicit missing mask + 2-layer MLP for heavy-tailed tabular features.

    The branch is zero-initialised at the output, so a v2 model starts from the same
    predictions as the content-only graph and learns how much table signal to add.
    """

    def __init__(self, features: int, width: int):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(features * 2, width), nn.LayerNorm(width), nn.GELU())
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        missing = ~torch.isfinite(values)
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        values = values.sign() * torch.log1p(values.abs())
        return self.output(self.input(torch.cat([values, missing.float()], dim=-1)))


class GraphLayer(nn.Module):
    """Typed attention with a cos/same-category bias added to the logits."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1, pointwise: bool = False):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads = width, heads
        self.pointwise = pointwise
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(dropout)
        self.bias_cos = nn.Parameter(torch.zeros(heads))
        self.bias_cat = nn.Parameter(torch.zeros(heads))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, same: torch.Tensor,
                allowed: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        b, length, width = x.shape
        head = width // self.heads
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, length, self.heads, head).transpose(1, 2)
        k = k.view(b, length, self.heads, head).transpose(1, 2)
        v = v.view(b, length, self.heads, head).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / head ** 0.5
        bias = (self.bias_cos[None, :, None, None] * cos[:, None]
                + self.bias_cat[None, :, None, None] * same[:, None])
        scores = scores + bias
        mask = (~allowed)[:, None, :, :] | padding[:, None, None, :]
        scores = scores.masked_fill(mask, -1e9)
        if self.pointwise:
            weights = F.silu(scores)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        else:
            weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        message = (weights @ v).transpose(1, 2).reshape(b, length, width)
        x = x + self.dropout(self.out(message))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class FeedGraphRanker(nn.Module):
    def __init__(self, width: int = 128, layers: int = 3, heads: int = 4, dropout: float = 0.1,
                 pointwise: bool = False, candidate_attention: bool = True,
                 tabular_features: int = 0, tabular_norm: str = "none"):
        super().__init__()
        if tabular_norm not in ("none", "log1p"):
            raise ValueError("tabular_norm must be 'none' or 'log1p'")
        self.item = nn.Linear(128, width)
        self.user = nn.Linear(128, width)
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
        self.tabular_norm = tabular_norm
        if tabular_features:
            self.tabular = (nn.Linear(tabular_features, width) if tabular_norm == "none"
                            else TabularEncoder(tabular_features, width))
        else:
            self.tabular = None
        self.layers = nn.ModuleList(
            GraphLayer(width, heads, dropout, pointwise) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.score = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.candidate_attention = candidate_attention

    @staticmethod
    def _one_hot(category: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        hot = F.one_hot(category.clamp(0, N_CATEGORIES - 1), N_CATEGORIES).float()
        return hot * valid[..., None].float()

    def forward(self, batch: dict) -> torch.Tensor:
        c_pad, h_pad = batch["c_pad"], batch["h_pad"]
        b, c_len = c_pad.shape
        h_len = h_pad.shape[1]
        c_emb = F.normalize(torch.nan_to_num(batch["c_emb"].float()), dim=-1)
        c_emb = c_emb.masked_fill(batch["c_missing"].bool()[..., None], 0.0)
        h_emb = F.normalize(torch.nan_to_num(batch["h_emb"].float()), dim=-1)
        h_emb = h_emb.masked_fill((batch["h_missing"].bool() | h_pad)[..., None], 0.0)
        user = F.normalize(torch.nan_to_num(batch["user"].float()), dim=-1)

        c_count = (~c_pad).sum(1).clamp(max=300)
        h_count = (~h_pad).sum(1).clamp(max=MAX_HISTORY)
        c_tokens = (self.item(c_emb) + self.category((batch["category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.missing(batch["c_missing"].long().clamp(0, 1))
                    + self.floats(torch.nan_to_num(batch["floats"].float()))
                    + self.feed_length(c_count)[:, None])
        if self.tabular is not None:
            tabular = batch["tabular"].float()
            if self.tabular_norm == "log1p":
                c_tokens = c_tokens + self.tabular(tabular)
            else:
                c_tokens = c_tokens + self.tabular(torch.nan_to_num(tabular, nan=0.0, posinf=0.0, neginf=0.0))
        positions = ((~h_pad).cumsum(1) - 1).clamp(0, MAX_HISTORY - 1)
        h_tokens = (self.item(h_emb) + self.category((batch["h_category"] + 128).clamp(0, N_CATEGORY - 1))
                    + self.event_type(batch["h_type"].clamp(0, N_TYPE - 1))
                    + self.event_source(batch["h_source"].clamp(0, N_SOURCE - 1))
                    + self.recency(positions) + self.missing(batch["h_missing"].long().clamp(0, 1)))
        u_token = self.user(user)[:, None] + self.history_length(h_count)[:, None]
        cats = torch.arange(N_CATEGORIES, device=c_pad.device)
        cat_tokens = self.cat_token(cats)[None].expand(b, -1, -1)

        c_valid = ~c_pad
        h_valid = ~h_pad
        h_hot = self._one_hot(batch["h_category"], h_valid)
        c_hot = self._one_hot(batch["category"], c_valid)
        cat_hot = F.one_hot(cats, N_CATEGORIES).float()[None].expand(b, -1, -1)
        cat_present = (h_hot.sum(1) + c_hot.sum(1)) > 0

        x = torch.cat([u_token, h_tokens, c_tokens, cat_tokens], dim=1)
        node_type = torch.cat([
            torch.zeros(b, 1, dtype=torch.long, device=c_pad.device),
            torch.ones(b, h_len, dtype=torch.long, device=c_pad.device),
            torch.full((b, c_len), CANDIDATE, dtype=torch.long, device=c_pad.device),
            torch.full((b, N_CATEGORIES), CATEGORY, dtype=torch.long, device=c_pad.device),
        ], dim=1)
        node_mask = torch.cat([
            torch.ones(b, 1, dtype=torch.bool, device=c_pad.device), h_valid, c_valid, cat_present
        ], dim=1)
        x = x + self.type_emb(node_type)

        emb = torch.cat([user[:, None], h_emb, c_emb,
                         torch.zeros(b, N_CATEGORIES, 128, device=c_pad.device)], dim=1)
        one_hot = torch.cat([torch.zeros(b, 1, N_CATEGORIES, device=c_pad.device), h_hot, c_hot,
                             cat_hot], dim=1)
        cos = emb @ emb.transpose(-1, -2)
        same = one_hot @ one_hot.transpose(-1, -2)

        rule = torch.tensor([
            [True, True, False, False],
            [True, True, False, False],
            [True, True, True, True],
            [False, True, True, True],
        ], device=c_pad.device)
        allowed = rule[node_type[:, :, None], node_type[:, None, :]]
        eye = torch.eye(allowed.shape[1], dtype=torch.bool, device=c_pad.device)
        allowed = allowed | eye
        if not self.candidate_attention:
            is_c = node_type == CANDIDATE
            allowed = allowed & ~(is_c[:, :, None] & is_c[:, None, :] & ~eye)

        padding = ~node_mask
        for layer in self.layers:
            x = layer(x, cos, same, allowed, padding)
        x = self.norm(x)
        candidates = x[:, 1 + h_len:1 + h_len + c_len]
        return self.score(candidates).squeeze(-1)
```
