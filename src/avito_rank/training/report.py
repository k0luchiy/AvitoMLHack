"""Writes the results table into the experiment README between markers:

<!-- results:start -->
...generated...
<!-- results:end -->
and machine-readable numbers into its frontmatter (val_ndcg, delta, delta_ci95), which
HYPOTHESES.md is built from. Everything else (hypothesis, conclusions) is written by people.
"""
from pathlib import Path

from ..core.frontmatter import set_frontmatter

START, END = "<!-- results:start -->", "<!-- results:end -->"


def render(results: dict, run_path: Path) -> str:
    val = results["val"]
    lines = [
        f"_Обновлено автоматически: {results['finished']}, commit `{results['git']['commit'][:7]}`"
        f"{' (dirty)' if results['git']['dirty'] else ''}, артефакты: `{run_path}`_",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| val NDCG | **{val['ndcg']:.5f}** |",
        f"| val NDCG@10 | {val['ndcg_at_10']:.5f} |",
        f"| val NDCG@30 | {val['ndcg_at_30']:.5f} |",
    ]
    train = results["train"]
    if "members" in train:  # blend (training/blend.py): nothing trained
        lines.append("| участники смеси (веса) | " + ", ".join(
            f"`{m}` ({w:g})" for m, w in zip(train["members"], train["weights"])) + " |")
    else:
        lines += [
            f"| лучший шаг | {results['best_step']} |",
            f"| train: лент / строк | {train['feeds']:,} / {train['rows']:,} |",
            f"| признаков | {results['n_features']} |",
            f"| время обучения, с | {results['train_time_sec']} |",
        ]
    if "vs_baseline" in results:
        b = results["vs_baseline"]
        lines.append(f"| Δ к `{b['baseline']}` (95% CI) | {b['delta']:+.5f} [{b['ci95'][0]:+.5f}, {b['ci95'][1]:+.5f}] |")
    if "mlflow" in results:
        lines.append(f"| MLflow run | `{results['mlflow']['run_id']}` |")
    lines += ["", "Срезы val NDCG:", ""]
    for name, groups in results["slices"].items():
        parts = []
        for k, v in groups.items():
            s = f"{k}: {v['ndcg']:.4f} ({v['feeds']})"
            if "recall30" in v:
                s += f", recall@30 {v['recall30']:.3f}, miss@30 {v['miss30']}"
            parts.append(s)
        lines.append(f"- {name}: " + ", ".join(parts))
    return "\n".join(lines)


def update_readme(readme: Path, results: dict, run_path: Path) -> None:
    if not readme.exists():
        return
    text = readme.read_text()
    if START not in text or END not in text:
        return
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    text = f"{head}{START}\n{render(results, run_path)}\n{END}{tail}"
    base = results.get("vs_baseline")
    text = set_frontmatter(text, {
        "val_ndcg": results["val"]["ndcg"],
        "delta": base["delta"] if base else None,
        "delta_ci95": base["ci95"] if base else None,
    })
    readme.write_text(text)
