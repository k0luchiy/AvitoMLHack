# docs — архитектура, дизайн моделей и инфраструктура

Навигация по внутренней технической документации проекта.
Для краткого обзора проекта на английском см. корневой [`README.md`](../README.md);
правила работы и протокол экспериментов — [`AGENTS.md`](../AGENTS.md) и [`CONTRIBUTING.md`](../CONTRIBUTING.md).

## Архитектура и инфраструктура

| Документ | О чём |
|---|---|
| [`architecture.md`](architecture.md) | устройство проекта, модули `src/avito_rank/`, поток данных, все семейства моделей, MLflow, проверенные факты о данных |
| [`slurm.md`](slurm.md) | единый запускатель `tools/launch.py`: локальный режим, `srun` и `sbatch` |
| [`mlflow.md`](mlflow.md) | соглашения MLflow, теги, метрики, офлайн-досылка (`tools/mlflow_sync.py`) и деплой сервера |
| [`resume-training.md`](resume-training.md) | чекпоинты, возобновление обучения (`nn.resume_from`) и передача весов (`nn.init_weights`) |
| [`fast-experiments.md`](fast-experiments.md) | ускорение нейросетей в 2.9×–6.6× (`attention_budget`, `nn_fast.py`, согласованный пересчёт `ema`/`lr`) и 3-ступенчатый скрининг |
| [`augmentations-guide.md`](augmentations-guide.md) | регуляризация и аугментации для нейросетевых ранкеров (modality dropout, `cf`/`it` dropout, history truncation) |

## Архитектуры моделей и планы экспериментов

| Документ | О чём |
|---|---|
| [`solo-transformer-architecture-brief.md`](solo-transformer-architecture-brief.md) | сводный архитектурный бриф для `SoloTransformerRanker`: физика данных, разбор всех NN/GNN и мотивация ключевых механизмов |
| [`feed-graph-architecture.md`](feed-graph-architecture.md) | гетерогенная графовая сеть ленты (`FeedGraphRanker`, `gd1`, метрики, планы H-073/H-074) |
| [`h058-mono-architecture.md`](h058-mono-architecture.md) | архитектура `MonoTransformerRanker` (H-058, `NeuromorphicSTM`, астроцитарная модуляция) |
| [`mono-transformer.md`](mono-transformer.md) | ранний проект моно-трансформера (H-058): постановка, диагностика, план абляций |
| [`final-sprint-plan.md`](final-sprint-plan.md) | итоговый срез системы (Solo 0.3910, ансамбли до 0.3925, `aged-val`, LOO-анализ семейств, `sid2`/`H-082`/`H-083`) |
| [`neural-graph-strategy.md`](neural-graph-strategy.md) | стратегия развития графов и трансформеров (H-073..H-076) |
| [`dnn-gnn-roadmap.md`](dnn-gnn-roadmap.md) | дорожная карта DNN/GNN и анализ применимости графовых подходов (H-063..H-065) |
| [`out-of-the-box-ideas.md`](out-of-the-box-ideas.md) | нестандартные гипотезы (турнирный реранкер, depletion/velocity, OT, intent capsules, seller clusters) |
| [`cluster-plans.md`](cluster-plans.md) | планы тяжёлых экспериментов для кластера |
| [`cluster-h058.md`](cluster-h058.md) | инструкция запуска серии H-058 на GPU-кластере |

## Исторические документы и шаблоны

| Документ | О чём |
|---|---|
| [`development-process.md`](development-process.md) | ранняя версия процесса (частично устарела; актуальные правила — в `../AGENTS.md`) |
| [`templates/`](templates/) | шаблоны документов (актуальный шаблон PR — в `../.github/pull_request_template.md`) |
