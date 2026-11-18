---
id: E-20261116-blend-40
hypothesis: H-018     # from HYPOTHESES.md
status: done            # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-16
baseline: E-20261116-lgb-item-stats-40
decision: accepted           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37057        # written by tools/train.py
delta: 0.00354           # written by tools/train.py (vs baseline)
delta_ci95: [0.00197, 0.00529] # written by tools/train.py
---

# E-20261116-blend-40

## Гипотеза

H-018 — Смесь моделей без ничьих (z-скоры внутри ленты) и усреднение по seed (общее описание — в `HYPOTHESES.md`).
Что именно проверяет этот эксперимент.

## Что меняется

Отличия от `baseline` (конфиг, признаки, модель). Код меняется в `src/`, здесь только ссылки.

## Критерий успеха

Задаётся до запуска. Например: Δ val NDCG ≥ +0.002 и 95% CI парного бутстрепа не включает 0.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-16T05:25:41, commit `a41f20d` (dirty), артефакты: `/home/koluchiy/Documents/work/runs/E-20261116-blend-40`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.37057** |
| val NDCG@10 | 0.24415 |
| val NDCG@30 | 0.31187 |
| участники смеси (веса) | `E-20261116-lgb-item-stats-40` (0.333333), `E-20261116-lgb-drop-hcnt1` (0.333333), `E-20261113-lgb-hist-v1` (0.333333) |
| Δ к `E-20261116-lgb-item-stats-40` (95% CI) | +0.00354 [+0.00197, +0.00529] |

Срезы val NDCG:

- feed_size: 5-20: 0.5707 (2693), 21-50: 0.4099 (3286), 51-100: 0.3280 (3138), 101-300: 0.2698 (5306)
- history: 0: 0.3654 (194), 1-63: 0.3869 (1760), 64-255: 0.3715 (8293), 256: 0.3622 (4176)
<!-- results:end -->

## Выводы и решение

Смесь трёх 40-шардовых моделей — `E-20261116-lgb-item-stats-40`, `E-20261116-lgb-drop-hcnt1` и `E-20261113-lgb-hist-v1` — даёт val NDCG **0,37057** против **0,36703** у baseline: Δ **+0,00354**, 95% CI **[+0,00197, +0,00529]**. CI не включает 0 — смесь лучше.

Участники разные по признакам: item-stats, item-stats без `h_cnt_t1`, hist-v1 без item-stats. Именно разнообразие признаковых наборов даёт прирост; z-скоры внутри ленты убирают разницу масштабов.

**Все результаты — 40 train-шардов из 512**; абсолютные значения не сравнимы с 170-шардовыми запусками (там blend-covis 0,3794). Вывод для полного протокола: смешивать модели с разными наборами признаков, а не только разные seed.
