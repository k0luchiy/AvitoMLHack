---
id: E-20261128-nn-feed-graph-v2-rich
hypothesis: H-073
status: abandoned
owner: k0luchiy
created: 2026-11-28
baseline: E-20261128-nn-feed-graph-v2-fixes
decision: inconclusive
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261128-nn-feed-graph-v2-rich

## Гипотеза

H-073 — Шаг B (`v2-rich`): добавление типизированных парных bias (`4×4×H` + `C→H recency`),
`QK-Norm + SwiGLU + SDPA`, векторизованного `PLE-16` по внутриленточным признакам
(`to_user`, `best`, `mean`, `recent8`, `h_max_s1`, `h_top5_mean`, `cc_max`, `cc_mean`,
`cat_share_feed`, `_dm`/`_rk`, `gapcat` H-059) со skip-соединением в `score` и
`collab_row_dropout=0.2` должно поднять как `history=0`, так и `feed_size=101-300`.

## Что меняется

Поверх Шага A (`E-20261128-nn-feed-graph-v2-fixes`) включаются:
`typed_edge_bias=True`, `modern_block=True`, `use_numeric_ple=True`, `collab_row_dropout=0.2`.

**Это bundle из 4 факторов, а не одиночная абляция:** по отдельности они не
разделяются в этом запуске; для атрибуции нужен отдельный конфиг с одним фактором.

**Практическая поправка 28.11:** run отменён. После PLE-фикса `py-spy` и A100-бенчмарк
показали, что оставшийся тормоз — `typed_edge_bias`: 1482 ms/шаг при `B=8, L=557` против
10.6 ms без него (`modern_block` добавляет только ~3 ms). Конфиг остановлен на ~600 шагах
за 40 минут и заменён на `E-20261128-nn-feed-graph-v2-fast-ple` без typed bias.
Старый run-каталог сохранён как `...__slow-typedmodern-20261128`.

## Критерий успеха

- Δ полного val NDCG ≥ **+0.001** к Шагу A с нижней границей 95% CI > 0;
- улучшение срезов `history=0` и `feed_size=101-300`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
