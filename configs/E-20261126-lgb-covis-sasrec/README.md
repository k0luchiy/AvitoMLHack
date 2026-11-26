---
id: E-20261126-lgb-covis-sasrec
hypothesis: H-064     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: antigravity
created: 2026-11-26
baseline: E-20261114-lgb-covis
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261126-lgb-covis-sasrec

## Гипотеза

H-064 — Causal Next-Item Sequential Encoder (`HistorySASRec`) на train до `2026-09-17` и фичи `seq_sasrec_v1` для GBDT (общее описание — в `HYPOTHESES.md`).
Шаг 2.4: добавление скоров замороженного `HistorySASRec` (`seq_sasrec_v1`) в одиночный `E-20261114-lgb-covis`.

## Что меняется

К базе `E-20261114-lgb-covis` (170 шардов, `train_from=2026-09-17`, `neg_per_feed=40`, `seed=42`) подключается `data.extra_feature_versions=["cf1", "seq_sasrec_v1"]` (`seq_cos`, `seq_zscore`, `seq_rank_pct`, `seq_diff_max`, `seq_diff_mean`, `seq_cat_logit`, `seq_last_cos_delta`).

## Критерий успеха

- `Δ full val NDCG >= +0.0005` к `0.377109` с нижней границей 95% парного бутстрепа > 0;
- положительный или неотрицательный сдвиг `Recall@30` на `101–300, 1 pos`;
- признаки `seq_*` входят в top-20 по feature importance (gain).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
