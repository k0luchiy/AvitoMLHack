# docs — процесс разработки и взаимодействия

| Документ | Для кого | О чём |
|---|---|---|
| `development-process.md` | люди и агенты | полный процесс: ветки, гипотезы, эксперименты, PR, ревью, кластер, артефакты |
| `mlflow.md` | люди и агенты | MLflow: роль, теги, метрики, артефакты, API, деплой |
| `cluster-plans.md` | люди и агенты | планы дорогих идей, которые ждут кластера: что, зачем, ресурсы, критерии |
| [`mono-transformer.md`](mono-transformer.md) | люди и агенты | ранний проект моно-трансформера (H-058) от 21.11: постановка, диагностика, план |
| [`h058-mono-architecture.md`](h058-mono-architecture.md) | люди и агенты | текущая реализованная архитектура H-058 (`MonoTransformerRanker`, `NeuromorphicSTM`, астроцит) |
| [`feed-graph-architecture.md`](feed-graph-architecture.md) | люди и агенты | всё о графовой сети (`FeedGraphRanker`, `gd1`, метрики 0.38368 / 0.38527, планы H-073/H-074 и исходник) |
| [`solo-transformer-architecture-brief.md`](solo-transformer-architecture-brief.md) | люди и агенты-архитекторы | сводный архитектурный бриф для нового соло-трансформера: физика данных, все NN/GNN архитектуры, мотивация решений, узкие места и гипотезы |
| [`neural-graph-strategy.md`](neural-graph-strategy.md) | люди и агенты | анализ результатов графов, трансформеров и синтетики; план H-073..H-076 |
| [`final-sprint-plan.md`](final-sprint-plan.md) | люди и агенты | сводка на 01.12 (`Solo` 0.39096, бленды до 0.39229, диагностика `sid2`/`itd1`) и план работ к 0.40000 |
| [`fast-experiments.md`](fast-experiments.md) | люди и агенты | почему NN были медленными, исправление `attention_budget`/bucketing и протокол быстрого скрининга архитектур |
| [`dnn-gnn-roadmap.md`](dnn-gnn-roadmap.md) | люди и агенты | дорожная карта DNN/GNN и разбор графовых идей (H-063..H-065) |
| [`cluster-h058.md`](cluster-h058.md) | люди и агенты | инструкция запуска серии H-058 (`mono-raw`, `mono-stm`, `mono-astrocyte`) на GPU-кластере |
| `templates/hypothesis.md` | автор гипотезы | шаблон файла гипотезы |
| `templates/experiment-meta.yaml` | автор эксперимента | шаблон `meta.yaml` |
| `templates/experiment-config.yaml` | автор эксперимента | шаблон `config.yaml` |
| `templates/experiment-job.yaml` | автор эксперимента | шаблон `job.yaml` для кластера |
| `templates/pull-request.md` | автор PR | шаблон описания PR |

Начните с `../AGENTS.md` (агенты) или `../CONTRIBUTING.md` (люди).
