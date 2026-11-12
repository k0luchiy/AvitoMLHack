# configs — эксперименты

Одна папка = один эксперимент `E-<YYYYMMDD>-<slug>`, проверяющий гипотезу из `../HYPOTHESES.md`:

- `README.md` — гипотеза, что меняется, критерий успеха (пишется **до** запуска), результаты
  (блок между `<!-- results:start -->` и `<!-- results:end -->` заполняет `tools/train.py`), решение;
- `config.py` — наследует `_base_/*.py` или конфиг другого эксперимента и переопределяет только своё.

Правила:

- изменили конфиг после запуска, результат которого сохранили, — это новый эксперимент;
- код не копируется в папку эксперимента: общая логика меняется в `src/` отдельным PR;
- `experiment.baseline` — с чем сравнивать (парный бутстреп по лентам val попадёт в README);
- чужие эксперименты не редактируются.

Создать: `uv run python tools/new_experiment.py <slug> --hypothesis H-NNN --owner <ник> --base <E-id>`.
Frontmatter README: `hypothesis` (обязательно), `status`, `decision`, `public_ndcg` — пишут люди;
`val_ndcg`, `delta`, `delta_ci95` — `tools/train.py`. Из них собирается таблица в `HYPOTHESES.md`.
Подробно: `../docs/architecture.md`.
