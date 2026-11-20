---
id: E-20261121-posthoc-topk
hypothesis: H-053
status: draft
owner: k0luchiy
created: 2026-11-21
baseline: E-20261116-blend-40-2
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261121-posthoc-topk

## Гипотеза

H-053 — Подавление негативов именно в top-k. 363 502 негатива в top-30 вытесняют позитивы; глобальные штрафы (H-040/H-044/H-049) не сработали. Проверяем локальное вмешательство: замену score на stage2 для несогласных top-k кандидатов.

## Что меняется

Нет обучения. Используются готовые val-предсказания `E-20261116-blend-40-2` (base) и `E-20261116-cv-stage2-blend40` (stage2). Режимы:

- `disagreement` — в top-30 заменяем score на stage2, если |z_base − z_stage2| > порога;
- `disagreement_large` — то же только для лент > 100.

Пороги cross-fit по 5 фолдам пользователей (выбор на обучающих фолдах, применение на удержанном). Код: `src/avito_rank/training/posthoc_router.py`.

## Критерий успеха (до запуска)

- число негативов в top-10/30 падает при сохранении recall@30;
- NDCG > base и статистически значимо > stage2 (95% CI парного бутстрепа не включает 0);
- если максимум — догнать stage2 без превышения, считать `inconclusive`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

_Заполняется после запуска._
