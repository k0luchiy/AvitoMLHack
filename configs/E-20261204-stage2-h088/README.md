---
id: E-20261204-stage2-h088
hypothesis: H-088
status: draft
owner: k0luchiy
created: 2026-12-04
baseline: E-20261130-stage2-all-diverse
decision: null
public_ndcg: null
val_ndcg: null
delta: null
delta_ci95: null
---

# E-20261204-stage2-h088

## Что меняется

Stage2 использует `E-20261204-blend-h088`. Настройки модели, пять фолдов по
пользователям и seed 0 наследуются от `E-20261130-stage2-all-diverse`.

## Критерий успеха

Минимум +0.002 полного val к Stage2, нижняя граница парного 95% ДИ
по пользователям выше нуля и положительные `aged_delta` и
`reweighted_delta`. Для лент 101–300 отдельно записываем recall@30.
Смотрим срезы по длинам лент и по отсутствию item-статистик.

## Запуск проверки

После обучения и получения OOF `val_pred.parquet` и `val_aged.parquet`
для обеих систем используем CLI ниже. Сначала сохраняем состаренные предсказания
каждого участника как `runs/<id>/val_aged.parquet`. Затем собираем aged-бленд и
выполняем OOF-скоринг Stage2. Команды предполагают, что `AVITO_WORK_DIR` указывает
на каталог запусков.

```bash
uv run python tools/predict.py configs/E-20261204-blend-h088/config.py \
    --split val --pred-name val_aged.parquet \
    --output "$AVITO_WORK_DIR/runs/E-20261204-blend-h088/val_aged.parquet"
uv run python tools/predict.py configs/E-20261204-stage2-h088/config.py \
    --split val --oof --pred-name val_aged.parquet \
    --output "$AVITO_WORK_DIR/runs/E-20261204-stage2-h088/val_aged.parquet" \
    --set data.eval_item_stats_until=2026-09-11 'data.extra_feature_versions=["cf1-aged"]'
```

Тот же порядок применяется к базовому Stage2 и его бленду.
Протокол границ по датам задан в [плане серии](../../HYPOTHESES.md).

```bash
uv run python tools/evaluate_residual.py configs/E-20261204-stage2-h088/config.py \
    --candidate E-20261204-stage2-h088
```

Проверяем указанные выше поля результата. Служебный `gate_passed`
в этом CLI использует критерий H-087 для recall@30.

## Результаты

<!-- results:start -->
<!-- results:end -->
