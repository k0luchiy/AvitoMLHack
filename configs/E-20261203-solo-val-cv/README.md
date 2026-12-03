---
id: E-20261203-solo-val-cv
hypothesis: H-085
status: draft
owner: k0luchiy
created: 2026-12-03
baseline: E-20261202-solo-ft-fast256
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-solo-val-cv

## Гипотеза

H-085. `Solo` (`0.39102`) учился только на топ-300 прод-ранкера из `train` и ни разу не видел
несмещённых лент широкого пула `val`/`test`. Бережный 5-fold OOF файнтюн самого `Solo` на
`val` должен адаптировать весь трансформер к широкому пулу кандидатов; `Stage2` без
128d-эмбеддингов уже даёт `+0.00031` на LB, значит сигнал в `val` есть.

## Что меняется

Новый режим `nn.val_cv_folds` в `training/nn.py` (PR `feat/nn-val-cv-finetune`), конфиг
наследует `E-20261202-solo-ft-fast256` и запускает:

- 5 фолдов по пользователям — тот же `user_folds(seed=0)`, что у `stage2-all-diverse`;
- fold k обучается на 4/5 `val` (~11.5k лент) от чекпоинта `E-20261202-solo-ft-fast256`;
- 2 эпохи при `B=64` (~360 шагов), `lr=2e-5`, `backbone_lr_mult=0.5`, `ema=0.99`,
  `warmup=50`, `loss=listwise_lambda_ndcg`, `aux_content_weight=0.2`;
- `empty_hist_prob=0`, `hist_event_dropout=0`, но `cf_dropout=0.35`, `it_dropout=0.20` —
  защита от переобучения на более свежие `item_stats` в `val`;
- оценка на отложенном фолде каждые ~0.25 эпохи (45 шагов), лучший чекпоинт `model/fold_k.pt`;
- `val_pred.parquet` — честный OOF по всем 5 фолдам; test — среднее `feed_zscore` пяти фолдов.

## Критерий успеха

Обязательный двойной гейт:

1. OOF val NDCG ≥ **0.39250** (Δ > +0.0015 к `solo-ft-fast256` 0.39102, нижняя граница 95% CI > 0);
2. честный OOF `aged-val` (`data.eval_item_stats_until=2026-09-11`,
   `data.extra_feature_versions=["cf1-aged"]`) > **0.39023** — прирост идёт от адаптации к пулу
   кандидатов, а не от свежести статистик.

Если гейт пройден — повторить тот же 5-fold файнтюн для `Decoupled-λ` и `FeedGraph H-074`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после запуска.
