---
id: E-20261113-lgb-item-stats
hypothesis: H-003     # from HYPOTHESES.md
status: running          # draft | running | done | failed | abandoned
owner: MonoBear123
created: 2026-11-13
baseline: E-20261113-lgb-recent-days
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261113-lgb-item-stats — статистики объявлений по train с временным holdout

## Гипотеза

H-003 — Статистики объявлений по train (CTR, CTR с поправкой на позицию, частота показов, средняя позиция у прод-ранкера) (общее описание — в `HYPOTHESES.md`).

65% кандидатов val встречались в train. Число показов, CTR (сырой и с поправкой на позицию), средняя позиция
у прод-ранкера и доля показов в топ-10 — сводка того, как объявление «работало» до ленты.

Holdout по времени, а не по шардам: шарды train случайны во времени, и строка train видела бы статистики
своих же дней (покрытие 93%), тогда как val/test — только прошлого (65% и 54%). Строки train берутся с 17.09,
статистики для них — по лентам до 15.09 (покрытие 61%, медиана 13 показов); val/test — по всему train
(65%, медиана 10). Зазор и покрытие у train и val совпадают.

Риск, найденный до запуска: на строках train связь статистик с меткой обратна val. Одиночные сигналы:

| сигнал | train 17–19.09 | val |
|---|---:|---:|
| случайный порядок | 0.3268 | 0.2893 |
| `it_n` (больше показов — выше) | 0.3143 | 0.3031 |
| `it_ctr_debiased` | 0.3320 | 0.2995 |
| `it_pos_mean` (меньше — выше) | 0.3190 | 0.2941 |

Прод-ранкер ставит новые объявления выше, а CTR в train падает с позицией, так что «новое» в train выглядит
лучше. Модель может выучить это и перенести на val; CTR с поправкой на позицию должен частично спасти.

## Что меняется

- `data.item_stats=True`, `item_stats_until="2026-09-15"`: 6 колонок `it_*` (`src/avito_rank/features/item_stats.py`);
  у непоказанных объявлений `it_n = it_pos = 0`, остальные — пусто.
- Контекст ленты дополнительно по `it_ctr`, `it_ctr_debiased`, `it_n`, `it_pos_mean` (ранг и отклонение от среднего).
- Остальное как в `E-20261113-lgb-recent-days` (train 17–19.09, 170 шардов, v1, та же модель).

## Критерий успеха

Δ val NDCG к `E-20261113-lgb-recent-days` ≥ +0.002 и 95% CI парного бутстрепа не включает 0.
Отклонить, если CI целиком ниже 0 или Δ < +0.002.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Что узнали, принимаем ли изменение, что делать дальше.
