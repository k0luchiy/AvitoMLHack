---
id: E-20261203-decv2-ft
hypothesis: H-081     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-12-03
baseline: E-20261129-decoupled-lambda-ndcg
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-decv2-ft

## Гипотеза

H‑081. Отдельная табличная поправка повышает NDCG Decoupled v2 и сохраняет его вклад в ансамбль с Solo.

## Что меняется

Файнтюн после полного претрейна победителя скрининга, 512 train-шардов позднего окна с 17.09. Item stats строятся по train до 15.09, признаки совместных просмотров берутся из `cf1`. Имя задания Slurm `decv2-ft`, ориентир 3–4 ч.

Перед запуском привязать `_base_` к конфигу полного претрейна победителя и сверить `nn.init_weights` с ID этого запуска. Сейчас в `_base_` стоит вариант 256×8 как заготовка, а `E-20261203-decv2-pre` — запланированный ID полного претрейна.

## Критерий успеха

Полный val NDCG ≥ 0.39000, NDCG на `history=0` ≥ 0.370, Spearman с `E-20261130-solo-finetune-v2` ≤ 0.90 и положительный LOO-вклад при добавлении модели в `E-20261130-blend-all-diverse`. Для aged-val (H‑025) повторить предсказания с `data.eval_item_stats_until=2026-09-11` и `data.extra_feature_versions=["cf1-aged"]`. Сравнить с базой на такой же версии aged-val.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Ожидает запуска.
