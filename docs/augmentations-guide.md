# Аугментации в нейросетевом ранжировании

Документ фиксирует аугментации `SoloTransformerRanker` / `FeedGraph v2+` / `Decoupled`
и их физический смысл: это компенсация сдвигов `train → val → test` и защита от
переобучения на ~20 проходах окна `17–19.09`, а не «размножение данных».

## 1. Что реализовано

| Аугментация | Где | Параметр (дефолт) | Смысл |
|---|---|---|---|
| Aging-aware collab dropout (`cf_*`, `it_*`, `gd1_*` + пересчёт `_dm`/`_rk` после дропаута) | `SoloTransformerRanker` (`AgingAwareTabularEncoder`) | `cf_dropout=0.35`, `it_dropout=0.20`, `gd1_dropout=0.25` | Покрытие `cf1` падает с 28.4% (train) до 18.1% (test), item stats — с 65% до 53.5%; пересчёт `_dm`/`_rk` убирает утечку синтетического пропуска |
| Синтетический `history = 0` | `SoloTransformerRanker._augment_history_pad` | `empty_hist_prob=0.04` | В train пустых историй ~1.2%; `fg500k` проваливается на `history=0`; доля увеличена в ~4× |
| History event dropout | `SoloTransformerRanker._augment_history_pad` | `hist_event_dropout=0.10` | Выравнивает длину истории и мешает зазубриванию 758k лент окна `17–19.09` |
| Modality dropout (`user`, `f1..f5`; только при `h_count > 0`) | `SoloTransformerRanker.forward` | Phase 1: `0.25 → 0.0` за 50% шагов; Phase 2: `0.0` | Лечит modality laziness при pretrain контентного бэкбона, не ломая `history=0` |
| `train_cap_t1` | `nn/data.py` (все модели) | `105` | Структурный сдвиг `h_cnt_t1` (KS=0.277: train мода ~200, val/test ~100) |
| Collab row dropout | `FeedGraph v2+` и `Decoupled` (`components.TabularEncoder`) | `0.20` | Защита от переобучения на счётчиках `17–19.09` и cold-start test |

## 2. Что намеренно не добавляли

- **Перемешивание кандидатов** не нужно: `FeedGraph`, `Decoupled`, `SoloTransformer`
  перестановочно эквивариантны по `C` (нет позиционных эмбеддингов кандидатов).
- **Wide-pool негативы из чужих лент** опасны: `f1–f3` — свойства пары `(user, item)`,
  их нельзя переносить от чужого пользователя.
- **Случайный обрез хвоста истории** пока не нужен: `train_cap_t1=105` +
  `hist_event_dropout=0.10` + `empty_hist_prob=0.04` уже дают регуляризацию.

## 3. Тюнинг по логам

- **Недообучение на 50k–100k** (высокий train loss, val ниже `fg100k=0.37867`):
  `cf_dropout=0.20`, `it_dropout=0.10`, `gd1_dropout=0.15`, `hist_event_dropout=0.05`.
- **`history=0` ниже 0.380**: `empty_hist_prob=0.06…0.08`; убедиться, что Phase 2
  идёт с `modality_dropout=0.0`.
- **Раннее плато/переобучение**: оставить дефолтные `cf/it/hist` и переходить к
  двухфазному H-074 (2.39M лент) с `backbone_lr_mult=0.2`.

## 4. Важное про modality dropout

Блок применяется **до** `normalize_feed_vectors` и только к лентам с `h_count > 0`:
зануляются `user` и `f1..f5`. Регрессионный тест
`test_modality_dropout_zeros_user_completely` проверяет, что при `modality_dropout=1.0`
замена `user`/`floats` не меняет скор на непустой истории и меняет его на `history=0`.
