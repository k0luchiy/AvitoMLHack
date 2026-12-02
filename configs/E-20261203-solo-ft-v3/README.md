---
id: E-20261203-solo-ft-v3
hypothesis: H-078     # from HYPOTHESES.md
status: draft            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-12-03
baseline: E-20261202-solo-ft-fast256
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-solo-ft-v3

## Гипотеза

H‑078. Проверяем, улучшают ли фиксы покрытия и отключение прореживания истории качество Solo на лентах без истории.

## Что меняется

Наследуем fast256 и стартуем от `E-20261129-solo-pretrain` на 512 train-шардах. Выключаем `empty_hist_prob` и `hist_event_dropout`, включаем `nonzero_cf_coverage` и `mask_cf_on_empty_hist`. Сохраняем `hstu_min_denom=1.0` для старого претрейна. Имя задания Slurm `solo-ft-v3`, ориентир 3 ч на fast256.

## Критерий успеха

NDCG на `history=0` > 0.3545, полный val NDCG ≥ 0.39096 и рост на aged-val. На aged-val сравниваем с fast256 при одинаковых `eval_item_stats_until=2026-09-15` и `cf1-aged`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Ожидает запуска.
