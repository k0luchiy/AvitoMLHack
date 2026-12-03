---
id: E-20261203-decv2-w192-pre-screen
hypothesis: H-081     # from HYPOTHESES.md
status: done
owner: k0luchiy
created: 2026-12-03
baseline: E-20261129-decoupled-pretrain
decision: rejected
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37849        # written by tools/train.py
delta: -0.00259          # written by tools/train.py (vs baseline)
delta_ci95: [-0.00429, -0.00094] # written by tools/train.py
---

# E-20261203-decv2-w192-pre-screen

## Гипотеза

H‑081. Проверяем, достаточно ли ширины 192 для контентного бэкбона Decoupled v2.

## Что меняется

Decoupled 192×6, два слоя на каждую стадию, 512 train-шардов, раннее окно до 17.09, без таблиц. LambdaNDCG, modality dropout 0.25→0.0 за первую половину, 25 000 шагов. Имя задания Slurm `decv2-w192-pre-screen`, ориентир 2.5 ч на A100.

## Критерий успеха

Среди прогонов с NDCG на `history=0` ≥ 0.368 выбираем максимальный полный val NDCG. Победителя продолжаем с `step_000025000.pt` до 50 000 шагов отдельным экспериментом. Создать его через `tools/new_experiment.py` с базой победившего скрининга, задать в `checkpoint.resume_from` его ID или путь к `step_000025000.pt`, выставить `nn.max_steps=50000`. Имя задания Slurm `decv2-pre`. Если порог не пройден ни одним скринингом, победителя нет.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-03T04:49:43, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261203-decv2-w192-pre-screen`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37849** |
| val NDCG@10 | 0.25474 |
| val NDCG@30 | 0.32236 |
| лучший шаг | 25000 |
| train: лент / строк | 3,156,748 / 247,535,048 |
| признаков | 12 |
| время обучения, с | 3951 |
| Δ к `E-20261129-decoupled-pretrain` (95% CI) | -0.00259 [-0.00429, -0.00094] |

Срезы val NDCG:

- feed_size: 5-20: 0.5821 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4174 (3286), recall@30 0.966, miss@30 157, 51-100: 0.3367 (3138), recall@30 0.702, miss@30 1444, 101-300: 0.2758 (5306), recall@30 0.401, miss@30 6218
- history: 0: 0.3714 (194), recall@30 0.706, miss@30 74, 1-63: 0.3931 (1760), recall@30 0.736, miss@30 689, 64-255: 0.3803 (8293), recall@30 0.704, miss@30 4676, 256: 0.3691 (4176), recall@30 0.701, miss@30 2380
- n_pos_bin: 1: 0.3739 (10742), recall@30 0.749, miss@30 2700, 2: 0.3741 (2217), recall@30 0.634, miss@30 1624, 3: 0.3890 (726), recall@30 0.551, miss@30 979, 4+: 0.4480 (738), recall@30 0.476, miss@30 2516
<!-- results:end -->

## Выводы и решение

Завершено: **0.37849** @25k, Δ к `decoupled-pretrain` **−0.00259** [−0.00429, −0.00094].
Порог `history=0 ≥ 0.368` пройден (**0.3714**), но по полному val проигрывает ширине 256
(`0.37910`, Δ −0.00060 [-0.00076, +0.00197] в пользу w256). Как самостоятельная ширина отклонена.
