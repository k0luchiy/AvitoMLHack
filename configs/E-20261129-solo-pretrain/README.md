---
id: E-20261129-solo-pretrain
hypothesis: H-078
status: running
owner: k0luchiy
created: 2026-11-29
baseline: E-20261129-solo-gate2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Первый запуск шёл ~11.6 ч и упёрся в 12-часовой лимит на 90k/200k (best **0.38168 @80k**,
на 90k — 0.38134, то есть кривая уже около плато). Старый процесс был запущен без
промежуточных чекпоинтов, поэтому его веса потерялись. После TIMEOUT автоматически
стартует `solo-pretrain-v2` (job `21030723`) с `save_every=10000`: лучшая EMA-модель
будет сохраняться каждые 10k шагов, и при повторном плато/таймауте её можно будет
использовать для finetune без ещё одного полного прогона.
