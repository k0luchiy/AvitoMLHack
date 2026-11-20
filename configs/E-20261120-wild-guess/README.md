---
id: E-20261120-wild-guess
hypothesis: H-049     # from HYPOTHESES.md
status: done             # draft | running | done | failed | abandoned
owner: k0luchiy
created: 2026-11-20
baseline: E-20261116-blend-40-2
decision: inconclusive           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.37055        # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261120-wild-guess

## Гипотеза

H-049 — Wild-guess suppression через confidence shrinkage/fallback (общее описание — в `HYPOTHESES.md`).

## Что меняется

Post-hoc confidence `P(|r|>0.5)` OOF; затем для top-10/top-30 кандидатов:
- `shrink`: score умножается на `1 − λ(1−confidence)`;
- `fallback`: при confidence < threshold заменяется на stage2 score.

Параметры выбираются на других фолдах. Кандидаты не удаляются и не перемешиваются случайно.

## Критерий успеха

Δ NDCG ≥ **+0.001** к base и/или stage2 с CI > 0. Если только top-k confidence информативна, но NDCG не растёт — это диагностика, не reranker.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-11-20T05:23:16 _

Base: **0.37055**; stage2: **0.37172**.

| mode | NDCG | Δ к base | 95% CI |
|---|---:|---:|---|
| shrink_top10 | **0.37055** | +0.00000 | [+0.00000, +0.00000] |
| shrink_top30 | **0.37041** | -0.00013 | [-0.00021, -0.00006] |
| fallback_top10 | **0.37175** | +0.00120 | [+0.00015, +0.00231] |
| fallback_top30 | **0.37203** | +0.00148 | [+0.00038, +0.00258] |
<!-- results:end -->

## Выводы и решение

**Fallback работает относительно base, но не превосходит stage2.**

- `shrink_top10`: Δ 0; `shrink_top30`: −0.00013 — shrinkage не помогает.
- `fallback_top10`: **0.37175**, Δ к base **+0.00120** [+0.00015, +0.00231].
- `fallback_top30`: **0.37203**, Δ к base **+0.00148** [+0.00038, +0.00258].
- Но против stage2 0.37172: `fallback_top30` +0.00031 [−0.00015, +0.00080], CI включает 0; `fallback_top10` +0.00003.

То есть confidence-aware fallback на stage2 **догоняет stage2**, но не создаёт нового лучшего результата. Wild-guess suppression через shrinkage не работает; fallback — только как локальный diagnostic/ансамбль. H-049 — inconclusive.

**Все результаты — 40-шардовая база; confidence OOF по пользователям.**
