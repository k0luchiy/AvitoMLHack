---
id: E-20261203-stage2-all-diverse-cv
hypothesis: H-076
status: done
owner: k0luchiy
created: 2026-12-03
baseline: E-20261130-stage2-all-diverse
decision: rejected       # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: 0.39236        # written by tools/train.py
delta: 0.00007           # written by tools/train.py (vs baseline)
delta_ci95: [-0.00056, 0.00065] # written by tools/train.py
---

# E-20261203-stage2-all-diverse-cv

## Гипотеза

H-076. `E-20261203-blend-all-diverse-cv` — лучший val-бленд (0.39251), а Stage2 поверх
предыдущего бленда дал +0.00030. Тот же 5-fold OOF Stage2 поверх нового бленда должен
поднять и val, и aged-val, и стать лучшей финальной системой.

## Что меняется

Один параметр относительно `E-20261130-stage2-all-diverse`:
`cv.init_from` → `E-20261203-blend-all-diverse-cv`. Протокол Stage2 не меняется:
5 фолдов по пользователям, `seed=0`, `with_train=False`, те же признаки и 20 итераций.

## Критерий успеха

- OOF val NDCG > **0.39229** (`E-20261130-stage2-all-diverse`) с нижней границей 95% CI > 0;
- честный aged-val > **0.39201** (`E-20261130-stage2-all-diverse`);
- сохранение срезов `101–300`, `history=0`, `n_pos=1`.

## Результаты

<!-- results:start -->
_Обновлено автоматически: 2026-12-03T20:42:34, commit `unknown`, артефакты: `/misc/home1/s0084/w/pc/work/runs/E-20261203-stage2-all-diverse-cv`_

| Метрика | Значение |
|---|---:|
| val NDCG | **0.39236** |
| val NDCG@10 | 0.27266 |
| val NDCG@30 | 0.33962 |
| лучший шаг | 20 |
| train: лент / строк | 14,423 / 1,389,971 |
| признаков | 127 |
| время обучения, с | 732 |
| Δ к `E-20261130-stage2-all-diverse` (95% CI) | +0.00007 [-0.00056, +0.00065] |

Срезы val NDCG:

- feed_size: 5-20: 0.5946 (2693), recall@30 1.000, miss@30 0, 21-50: 0.4337 (3286), recall@30 0.971, miss@30 131, 51-100: 0.3545 (3138), recall@30 0.738, miss@30 1278, 101-300: 0.2865 (5306), recall@30 0.427, miss@30 5990
- history: 0: 0.3631 (194), recall@30 0.721, miss@30 71, 1-63: 0.4043 (1760), recall@30 0.761, miss@30 632, 64-255: 0.3951 (8293), recall@30 0.723, miss@30 4410, 256: 0.3832 (4176), recall@30 0.715, miss@30 2286
- n_pos_bin: 1: 0.3883 (10742), recall@30 0.766, miss@30 2517, 2: 0.3863 (2217), recall@30 0.659, miss@30 1510, 3: 0.4022 (726), recall@30 0.563, miss@30 951, 4+: 0.4606 (738), recall@30 0.499, miss@30 2421
<!-- results:end -->

## Выводы и решение

Завершено: **0.39236** @20. Δ к `E-20261130-stage2-all-diverse` (0.39229) —
**+0.00007** [−0.00056, +0.00065], то есть Stage2 поверх CV-бленда не добавляет ничего.
Более того, относительно собственной базы (`blend-all-diverse-cv` 0.39251) стекер
**ухудшает** результат на −0.00015: 20 деревьев на 14 признаках не находят сигнала сверх
уже усреднённого 5-fold Solo.

Честный aged-val: **0.39153** против **0.39201** у `stage2-all-diverse` (−0.00048,
95% CI [−0.00112, +0.00018]). На состаренных признаках CV-бленд как база тоже хуже.

**Решение: rejected.** Stage2 работает только поверх «сырого» `blend-all-diverse`
(+0.00030), а поверх уже сглаженного fold-усреднением CV-бленда — нет. Финальным
кандидатом остаётся `E-20261130-stage2-all-diverse` (val 0.39229, aged 0.39201,
public 0.38272); `blend-all-diverse-cv` — лучший val (0.39251), но aged 0.39152.

