# План полных прогонов на кластере (512 шардов)

10 экспериментов: база → лучшая одиночная модель → непохожие модели → смеси → вторая ступень → Kumo → финальная смесь. Все конфиги лежат в `configs/E-20261124-*`, критерии зафиксированы в README до запуска. Запуск — только через закоммиченные конфиги, **без `--set`**, через `tools/launch.py`.

## Подготовка

```bash
cd /home/s0084/w/pc/projects/AvitoMLHack
export AVITO_DATA_DIR=/home/s0084/w/pc/projects/AvitoMLHack/hack_materials/dataset/competition
export AVITO_WORK_DIR=/home/s0084/w/pc/work

df -h "$AVITO_WORK_DIR"                         # нужно место под covis на 512 шардов
sinfo -N -o '%N %P %t %G %m'                    # доступность GPU

# covis-кэш на ВСЕ 512 шардов (иначе lgb-covis обучится только на 170)
.venv/bin/python tools/build_covis.py --version cf1 \
  --until 2026-09-15 --train-from 2026-09-17 --train-files 512 --workers 3
ls "$AVITO_WORK_DIR/features/cf1/train"/*.parquet | wc -l   # 512
```

## Порядок запуска

Шаблон команды (подставить `CFG`):

```bash
.venv/bin/python tools/launch.py srun \
  -w tesla-a101 -p hiperf --gres=gpu:1 \
  --mem=60G -t 06:00:00 -c 14 \
  -- tools/train.py "$CFG"
```

| # | CFG | Зависимости | Цена |
|---|---|---|---|
| 1 | `configs/E-20261124-lgb-item-stats-full/config.py` | готовый кэш v1 на 512 | ~2 ч |
| 2 | `configs/E-20261124-lgb-covis-full/config.py` | #1, кэш `cf1` на 512 | ~2.5 ч |
| 3 | `configs/E-20261124-cb-covis-full/config.py` | #1, `cf1`, `--extra catboost`, до 80 ГБ RAM | 2–4 ч |
| 4 | `configs/E-20261124-nn-listwise-full/config.py` | #1, CUDA | 4–8 ч |
| 5 | `configs/E-20261124-nn-multitask-full/config.py` | #4, CUDA | 4–8 ч |
| 6 | `configs/E-20261124-blend-top3/config.py` | #1, #2, #3 | минуты |
| 7 | `configs/E-20261124-blend-with-nn/config.py` | #6, #4 | минуты |
| 8 | `configs/E-20261124-stage2-full/config.py` | #7 | ~20 мин |
| 9 | `configs/E-20261124-kumo-full/config.py` | #2 (`cf1`), `--extra kumo`, CUDA | ~1 ч |
| 10 | `configs/E-20261124-final-blend/config.py` | #1–#5, #8, #9 | минуты |

Для #3 и #9 добавьте соответствующий extra в `uv sync` (в окружении уже установлены все extras). Для #4/#5 замените `--mem=60G` на `--mem=40G` — NN читает сырые шарды потоково.

## Контрольные точки

- После каждого запуска — свежий `results.json` в `$AVITO_WORK_DIR/runs/<id>/`, блок результатов в README и строка в `HYPOTHESES.md`.
- Если `delta` пустой — проверьте, что `val_pred.parquet` baseline-запуска лежит в `$AVITO_WORK_DIR/runs/<baseline>/`.
- Ранговую корреляцию скоров внутри ленты между участниками смеси смотрите через `tools/compare_val.py`.
- Абсолютные значения NDCG сравнимы только внутри этой серии (все 512 шардов, seed 42, полный val). С 40/170-шардовыми запусками корректно сравнивать только Δ внутри одной серии.

## Риски

- `hiperf` пускает только GPU-задачи; все карты на `tesla-a101/a100/v100` могут быть заняты — запуски встанут в очередь. Для сборки covis/признаков GPU не нужен — делать на узле входа.
- CatBoost на 24 млн строк может требовать больше 60 ГБ; при OOM поднять `--mem` и/или снизить `depth`.
- Kumo (#9) использует внешнюю предобученную модель — включать в финальный сабмит только после подтверждения.
- Не запускать два задания с одним ID в общую рабочую папку: `prepare_run` откажется перезаписывать готовый результат.
