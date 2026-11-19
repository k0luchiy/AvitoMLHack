---
id: E-20261120-topk-probability
hypothesis: H-046     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-20
baseline: 
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261120-topk-probability

## Гипотеза

H-046 — Top-k probability с class weights и threshold (общее описание — в `HYPOTHESES.md`).

## План

1. Target `y=1 and base_rank<=k` для k=10/30.
2. LightGBM binary с `scale_pos_weight = neg/pos`.
3. 5 фолдов по пользователям, inner 20% калибровка.
4. Threshold выбирается по максимальному F1 на OOF.
5. 5% equal-frequency bins по вероятности; precision/recall/F1.

Ранжирование не меняется.

## Критерий успеха

Top-k модели должны иметь ненулевые precision/recall и осмысленные 5% bins; NDCG не меняется. Это диагностика membership, а не reranker.

## Результаты

<!-- results:start -->
_Top-k probability: class-weighted binary model; NDCG не меняется._

| k | prevalence | Brier | ECE | threshold | precision | recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.582% | 0.0054 | 0.0002 | 0.0830 | 0.106 | 0.500 | 0.176 |
| 30 | 1.000% | 0.0095 | 0.0003 | 0.0854 | 0.115 | 0.286 | 0.164 |

Полные 5% bins: `$AVITO_WORK_DIR/runs/<id>/topk_bins.csv`.
<!-- results:end -->

## Выводы и решение

**Top-k membership стал осмысленным, но остаётся слабым.**

- `top10`: prevalence **0.582%**; при threshold 0.083 — precision **0.106**, recall **0.500**, F1 **0.176**.
- `top30`: prevalence **1.000%**; при threshold 0.085 — precision **0.115**, recall **0.286**, F1 **0.164**.
- 5% bins: почти вся масса вероятностей в 0–5%; верхний бакет 95–100% имеет фактический rate **8.27%** для top10 и **8.54%** для top30 — lift ~14× и ~8.5× к prevalence. То есть высокий p действительно обогащает top-k, но разрешение/точность низкие.

Это диагностика membership, не reranker: NDCG не меняется. Для практического использования нужен либо более сильный top-k target, либо top-k внутри позитивов, либо threshold под конкретную precision. H-046 — inconclusive.

**Все результаты — 40 train-шардов; val полный.**
