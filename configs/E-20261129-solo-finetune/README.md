---
id: E-20261129-solo-finetune
hypothesis: H-078
status: draft
owner: k0luchiy
created: 2026-11-29
baseline: E-20261127-nn-feed-graph-500k
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261129-solo-finetune

## Гипотеза

H-078 (Фаза 2): двухпоточное дообучение на окне `17–19.09` от контентного претрейна
`E-20261129-solo-pretrain` с `backbone_lr_mult=0.2`, вспомогательным контентным лоссом
`aux_content_weight=0.2` и `AgingAwareTabularEncoder` + `coverage_gate` превосходит
`FeedGraph 500k` (`0.38368`) и устраняет провал на `history=0`.

## Что меняется

- Наследует `E-20261129-solo-gate2` (или `gate1` в соответствии с лучшим вариантом абляции);
- `data`: `train_from="2026-09-17"`, `train_until=None`, `item_stats=True`, `item_stats_until="2026-09-15"`,
  `extra_feature_versions=["cf1"]` (при прохождении гейта `gd1` расширить до `["cf1", "gd1"]` и `MONO_TABULAR_COLUMNS + GD1_COLUMNS`);
- `nn`: `use_tabular=True`, `tabular_columns=MONO_TABULAR_COLUMNS`, `init_weights="E-20261129-solo-pretrain"`,
  `lr=3e-4`, `backbone_lr_mult=0.2`, `aux_content_weight=0.2`, `modality_dropout=0.0`,
  `max_steps=250000`, `eval_every=5000`;
- `hooks`: `early_stopping(patience=6)`.

## Критерий успеха

- Полный val NDCG ≥ **0.385** (Δ > 0 к `E-20261127-nn-feed-graph-500k` с 95% CI > 0);
- восстановление среза `history=0` (≥ `0.385`) и рост на `101-300` и `n_pos=1`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
