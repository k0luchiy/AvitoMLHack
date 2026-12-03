---
id: E-20261130-blend-all-diverse
hypothesis: H-076
status: done
owner: k0luchiy
created: 2026-11-30
baseline: E-20261130-solo-finetune-v2
decision: inconclusive
public_ndcg: 0.38241       # public LB
val_ndcg: 0.39199
delta: 0.00104
delta_ci95: [-0.00028, 0.00227]
---

# E-20261130-blend-all-diverse

## Гипотеза

H-076 — Проверка, даёт ли добавление loss-diversity и неуязвимого к старению pure-content якоря дополнительный прирост и устойчивость на длинных/холодных лентах.

## Что меняется

Широкий 6-модельный ансамбль с loss-diversity (softmax `decoupled-v1`) и pure-content якорем (`solo-pretrain` без `it_*/cf1`): 45% Solo-ft + 10% Solo-pre + 18% Decoupled-λ + 7% Decoupled-v1 + 10% FeedGraph H-074 + 10% GBDT.
Штатная z-нормировка внутри ленты (`training/blend.py`), веса зафиксированы до запуска.
Сравнение парным бутстрепом напрямую с новым одиночным лидером `E-20261130-solo-finetune-v2` (0.39096).

## Критерий успеха (до запуска)

- val NDCG > **0.39096** (`solo-finetune-v2`) с нижней границей 95% CI парного бутстрепа > 0;
- улучшение или сохранение на `feed_size=101-300` (≥ 0.2857, recall@30 ≥ 0.428) и `n_pos=1` (≥ 0.3867);
- восстановление среза `history=0` (выше 0.3545 у Solo).

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-30T23:46:45, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261130-blend-all-diverse`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.39199** |
| val NDCG@10 | 0.27218 |
| val NDCG@30 | 0.33913 |
| участники смеси (веса) | `E-20261130-solo-finetune-v2` (0.45), `E-20261129-solo-pretrain` (0.1), `E-20261129-decoupled-lambda-ndcg` (0.18), `E-20261128-nn-decoupled-v1` (0.07), `E-20261128-nn-feed-graph-h074-fast-finetune` (0.1), `E-20261124-blend-top3` (0.1) |
| Δ к `E-20261130-solo-finetune-v2` (95% CI) | +0.00104 [-0.00028, +0.00227] |

Срезы val NDCG:

- feed_size: 5-20: 0.5965 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4327 (3286), recall@30 0.971, miss@30 132, 51-100: 0.3533 (3138), recall@30 0.736, miss@30 1287, 101-300: 0.2859 (5306), recall@30 0.427, miss@30 5991
- history: 0: 0.3657 (194), recall@30 0.739, miss@30 67, 1-63: 0.4031 (1760), recall@30 0.759, miss@30 635, 64-255: 0.3945 (8293), recall@30 0.723, miss@30 4417, 256: 0.3836 (4176), recall@30 0.714, miss@30 2291
- n_pos_bin: 1: 0.3881 (10742), recall@30 0.765, miss@30 2522, 2: 0.3849 (2217), recall@30 0.657, miss@30 1519, 3: 0.4034 (726), recall@30 0.564, miss@30 950, 4+: 0.4584 (738), recall@30 0.499, miss@30 2419
<!-- results:end -->

## Выводы и решение

Завершено: **0.39199**, Δ к `solo-finetune-v2` **+0.00104** [−0.00028, +0.00227] (`p<=0 = 0.054`; к прежнему бленду `0.38838` Δ **+0.00361** [+0.00209, +0.00513], `p=0.000`).
Лучший баланс по всем срезам: `history=0` вырос до **0.3657** (+0.0112 к Solo, `miss@30` 71 → 67), `has_cold_pos` вырос на +0.00302 (0.4054 → 0.4085), `n_pos=1` 0.3867 → **0.3881**. По строгому критерию CI > 0 к Solo — `inconclusive`, но выбран базой для Stage2 и проверки `sid2`.
