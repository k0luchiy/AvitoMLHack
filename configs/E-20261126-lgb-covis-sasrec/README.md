---
id: E-20261126-lgb-covis-sasrec
hypothesis: H-072     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: antigravity
created: 2026-11-26
baseline: E-20261114-lgb-covis
decision: rejected           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37579        # written by tools/train.py
delta: -0.00132              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261126-lgb-covis-sasrec

## Гипотеза

H-072 — Causal Next-Item Sequential Encoder (`HistorySASRec`) на train до `2026-09-17` и фичи `seq_sasrec_v1` для GBDT (общее описание — в `HYPOTHESES.md`).
Шаг 2.4: добавление скоров замороженного `HistorySASRec` (`seq_sasrec_v1`) в одиночный `E-20261114-lgb-covis`.

## Что меняется

К базе `E-20261114-lgb-covis` (170 шардов, `train_from=2026-09-17`, `neg_per_feed=40`, `seed=42`) подключается `data.extra_feature_versions=["cf1", "seq_sasrec_v1"]` (`seq_cos`, `seq_zscore`, `seq_rank_pct`, `seq_diff_max`, `seq_diff_mean`, `seq_cat_logit`, `seq_last_cos_delta`).

## Критерий успеха

- `Δ full val NDCG >= +0.0005` к `0.377109` с нижней границей 95% парного бутстрепа > 0;
- положительный или неотрицательный сдвиг `Recall@30` на `101–300, 1 pos`;
- признаки `seq_*` входят в top-20 по feature importance (gain).

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-27T04:41:35, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261126-lgb-covis-sasrec`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37579** |
| val NDCG@10 | 0.25022 |
| val NDCG@30 | 0.31895 |
| лучший шаг | 200 |
| train: лент / строк | 251,726 / 7,948,174 |
| признаков | 143 |
| время обучения, с | 529 |

Срезы val NDCG:

- feed_size: 5-20: 0.5727 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4162 (3286), recall@30 0.961, miss@30 170, 51-100: 0.3364 (3138), recall@30 0.707, miss@30 1424, 101-300: 0.2741 (5306), recall@30 0.388, miss@30 6306
- history: 0: 0.3669 (194), recall@30 0.709, miss@30 75, 1-63: 0.3913 (1760), recall@30 0.730, miss@30 706, 64-255: 0.3785 (8293), recall@30 0.699, miss@30 4721, 256: 0.3642 (4176), recall@30 0.696, miss@30 2398
- n_pos_bin: 1: 0.3716 (10742), recall@30 0.744, miss@30 2752, 2: 0.3705 (2217), recall@30 0.627, miss@30 1655, 3: 0.3841 (726), recall@30 0.545, miss@30 992, 4+: 0.4447 (738), recall@30 0.481, miss@30 2501
<!-- results:end -->

## Выводы и решение

Гейт **провален**. Одиночный `lgb-covis + seq_sasrec_v1` дал **0.37579**:
- против опубликованной базы `0.377109` — **−0.00132**;
- против свежего 170-шарового control `0.37652` — **−0.00073**, парный бутстреп
  [−0.00272, +0.00131]; NDCG@30 — −0.00037 [−0.00251, +0.00191].

`seq_*` действительно вошли в top-20 gain (`seq_last_cos_delta` — 17-е, `seq_rank_pct` —
18-е, `seq_zscore` — 22-е), но NDCG не вырос. Причина, вероятно, в том, что GBDT уже
видит `cos`, `h_max`, `h_max_t*` и `cos_dm`; последовательный сигнал в этом виде
дублирует их, а не добавляет новую информацию.

При этом сам `HistorySASRec` zero-shot лучше простых косинусов: V100 10k — **0.34854**
против `cos_max_history` 0.34228 (+0.0063); CPU 10k — 0.34773. То есть энкодер учится,
но его фичи не конвертируются в GBDT-прирост на 170 шардах. Это отрицательный результат
для **конкретного набора** `seq_sasrec_v1` (CPU, `max_len=128`, 10k), а не приговор
архитектуре: A100 20k дал уже **0.35094**, и кривая росла.

Финальная проверка на A100-фичах 20k-модели дала **0.37634** (Δ −0.00018 к control
0.37652), на V100-10k — **0.37653** (Δ +0.00000); энкодер вышел на плато (40k: 0.35075 @25k).
Ни один набор `seq_*` не даёт GBDT-прироста → `rejected` для H-072 в этом виде.
Возвращаться к последовательному энкодеру имеет смысл только как к ветке `Feed-Graph`
(sequence-aware pretrain), а не как к скалярным фичам GBDT.
