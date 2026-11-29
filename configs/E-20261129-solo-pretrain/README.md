---
id: E-20261129-solo-pretrain
hypothesis: H-078
status: done
owner: k0luchiy
created: 2026-11-29
baseline: E-20261129-solo-gate2
decision: inconclusive
public_ndcg: null
val_ndcg: 0.38498
delta: 0.00081
delta_ci95: [-0.00157, 0.00327]
---

# E-20261129-solo-pretrain

## Гипотеза

H-078 (Фаза 1): контентный претрейн `SoloTransformerRanker` на всех `2.39M` лентах
(`train_until="2026-09-17"`, без `item_stats`/`cf1`/`tabular`) с линейно затухающим
`modality_dropout` (`0.25 -> 0.0` за первую половину обучения) формирует сильный холодный
контентный бэкбон и служит базой `init_weights` для Фазы 2 (`E-20261129-solo-finetune`).

## Что меняется

- Наследует конфигурацию `E-20261129-solo-gate2` (при победе `gate1` на абляции переключить `_base_` на `gate1`);
- `data`: `train_from=None`, `train_until="2026-09-17"`, `item_stats=False`, `extra_feature_versions=[]`;
- `nn`: `use_tabular=False`, `tabular_columns=None`, `modality_dropout=0.25`,
  `modality_dropout_end=0.0`, `modality_dropout_decay_frac=0.5`, `lr=6e-4`, `max_steps=200000`, `eval_every=10000`, `save_every=10000`.

## Критерий успеха

- Устойчивое контентное качество без табличных признаков (`≥ 0.372` на val) и чистый перенос весов
  и `numeric.edges` в `E-20261129-solo-finetune`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T01:20:59, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261129-solo-pretrain`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.38498** |
| val NDCG@10 | 0.26330 |
| val NDCG@30 | 0.33096 |
| лучший шаг | 190000 |
| train: лент / строк | 12,716,875 / 997,231,449 |
| признаков | 12 |
| время обучения, с | 86944 |
| Δ к `E-20261129-solo-gate2` (95% CI) | +0.00081 [-0.00157, +0.00327] |

Срезы val NDCG:

- feed_size: 5-20: 0.5886 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4228 (3286), recall@30 0.967, miss@30 148, 51-100: 0.3463 (3138), recall@30 0.729, miss@30 1324, 101-300: 0.2811 (5306), recall@30 0.416, miss@30 6083
- history: 0: 0.3511 (194), recall@30 0.707, miss@30 75, 1-63: 0.3978 (1760), recall@30 0.748, miss@30 657, 64-255: 0.3881 (8293), recall@30 0.718, miss@30 4508, 256: 0.3750 (4176), recall@30 0.708, miss@30 2315
- n_pos_bin: 1: 0.3792 (10742), recall@30 0.759, miss@30 2584, 2: 0.3842 (2217), recall@30 0.649, miss@30 1557, 3: 0.4024 (726), recall@30 0.554, miss@30 972, 4+: 0.4538 (738), recall@30 0.492, miss@30 2442
<!-- results:end -->

## Выводы и решение

Итог: **0.38498** @190k, Δ к gate2 +0.00081 [−0.00157, +0.00327]. Плато выше 0.384,
но уровень 0.385 не доказан. Чекпоинты сохранены, готов к фазированному finetune.
