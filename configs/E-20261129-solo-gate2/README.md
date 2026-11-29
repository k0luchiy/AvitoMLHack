---
id: E-20261129-solo-gate2
hypothesis: H-078
status: running
owner: k0luchiy
created: 2026-11-29
baseline: E-20261129-solo-gate1
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261129-solo-gate2

## Гипотеза

H-078 (Gate 2): добавление `listwise_lambda_ndcg` (`HybridListwiseLambdaNDCG`) и гибридных голов
`hybrid_hstu=True` поверх `E-20261129-solo-gate1` улучшает ранжирование на срезах `101-300`,
`n_pos=1` и внутри `top-30`.

## Что меняется

- Наследует `E-20261129-solo-gate1`;
- `nn`: `loss="listwise_lambda_ndcg"`, `hybrid_hstu=True`.

## Критерий успеха

- Δ полного val NDCG ≥ **+0.001** к `E-20261129-solo-gate1` с нижней границей 95% CI > 0;
- рост на срезах `101-300` и `n_pos=1`.

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Первый запуск (`21029779`/`21029780`) был убит по **10-часовому лимиту Slurm** на 70k из 200k
(`State=TIMEOUT`, не падение). Лучший val NDCG на 70k: **0.38285**, кривая ещё росла.
Модель не сохранилась: чекпоинт пишется только в `finish`, поэтому run перезапущен
(`21030539`) с лимитом 32 часа. После завершения здесь будут итоговые цифры.
