---
id: E-20261203-solo-ft-pal
hypothesis: H-084     # from HYPOTHESES.md
status: draft
owner: k0luchiy
created: 2026-12-03
baseline: E-20261203-solo-ft-v3
decision: null           # accepted | rejected | inconclusive
public_ndcg: null        # score on the leaderboard, if submitted (filled by a person)
val_ndcg: null           # written by tools/train.py
delta: null              # written by tools/train.py (vs baseline)
delta_ci95: null         # written by tools/train.py
---

# E-20261203-solo-ft-pal

## Гипотеза

H-084 — PAL: аддитивная башня позиции показа в Solo. На `train` ленты собраны в порядке
прод-ранкера с сильным position bias: CTR 5.95% на позициях 0–9, 3.14% на 10–29, 1.67% на
30–99 и 1.00% на 100+. Solo вынужден кодировать вероятность показа через контентные
признаки, а на случайном `val`/`test` этот bias только вредит. Аддитивная башня
`b_pos(pos, feed_len)`, работающая строго в `train()` и отбрасываемая на `eval()`,
должна очистить `logits_rel` от позиционного смещения прод-ранкера.

## Что меняется

Наследуем `E-20261203-solo-ft-v3` (fast256: B=256, 15k шагов, lr=6e-4, ema=0.998,
`init_weights=E-20261129-solo-pretrain`) и включаем единственный новый флаг
`nn.use_pos_tower=True`:

- `src/avito_rank/nn/data.py`: `include_train_pos` читает реальную колонку `pos` **только**
  для `split="train"` (строки внутри ленты перемешаны, поэтому `pos`, а не `arange`);
  в `collate` добавляется `batch["pos"]` (`[B, N]`, 0 на padding).
- `src/avito_rank/nn/solo_transformer.py`: изолированная башня
  `pos_emb(pos) + pos_feed_emb(feed_len) → MLP → b_pos`, zero-init последнего слоя;
  `b_pos` прибавляется к `logits` и `s_content` только при `self.training` и наличии `pos`.
- На `val`/`test` башня не вызывается вообще: выход модели равен `logits_rel`.

## Критерий успеха

- val NDCG ≥ **0.3918** (значимый прирост к `solo-ft-fast256` 0.39102; нижняя граница 95% CI > 0);
- рост на срезе `101–300` (у базы 0.2853);
- если сработает — сразу запускать `solo-pretrain-pal` (главный bias сидит в контентном претрейне).

## Результаты

<!-- results:start -->
_Заполняется автоматически `tools/train.py`._
<!-- results:end -->

## Выводы и решение

Заполняется после запуска.
