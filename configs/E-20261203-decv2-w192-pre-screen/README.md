---
id: E-20261203-decv2-w192-pre-screen
hypothesis: H-081     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-12-03
baseline: E-20261129-decoupled-pretrain
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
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
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Ожидает запуска.
