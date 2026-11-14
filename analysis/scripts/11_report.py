"""11 — assemble the final markdown report from CSVs and figures."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src.common import REPO_ROOT, load_config


def read(cfg: dict, name: str) -> pl.DataFrame | None:
    path = cfg["output_dir"] / "csv" / name
    if not path.exists():
        print(f"warning: missing {path}")
        return None
    return pl.read_csv(path)


def fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        if value.is_integer():
            return str(int(value))
        if 0 < abs(value) < 0.001:
            return f"{value:.2e}"
        return f"{value:.4f}"
    return str(value).replace("|", "\\|")


def md_table(df: pl.DataFrame | None, cols: list[str] | None = None, max_rows: int = 15) -> str:
    if df is None or df.height == 0:
        return "_нет данных_\n"
    if cols:
        df = df.select([c for c in cols if c in df.columns])
    df = df.head(max_rows)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for row in df.iter_rows():
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def image(cfg: dict, name: str, caption: str) -> str:
    path = cfg["output_dir"] / "figures" / name
    if not path.exists():
        return ""
    return f"![{caption}](../figures/{name})\n"


def main() -> None:
    cfg = load_config()
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        commit = "unknown"

    inv = read(cfg, "inventory.csv")
    quality = read(cfg, "quality_issues.csv")
    overall = read(cfg, "target_overall.csv")
    by_size = read(cfg, "target_by_feed_size.csv")
    by_hist = read(cfg, "target_by_history.csv")
    by_cat = read(cfg, "target_by_category.csv")
    assoc = read(cfg, "target_association.csv")
    vif = read(cfg, "vif.csv")
    shift = read(cfg, "shift_ks.csv")
    adv_auc = read(cfg, "adversarial_auc.csv")
    segments = read(cfg, "segment_stats.csv")
    emb = read(cfg, "embedding_stats.csv")
    user_emb = read(cfg, "user_embedding_stats.csv")
    cos_t = read(cfg, "cosine_by_target.csv")
    hist_cos_t = read(cfg, "history_cosine_by_target.csv")
    purity = read(cfg, "nn_category_purity.csv")
    ndcg_k = read(cfg, "ndcg_at_k.csv")
    recall = read(cfg, "topk_recall.csv")
    comparison = read(cfg, "model_comparison.csv")
    deltas = read(cfg, "bootstrap_deltas.csv")
    experiments = read(cfg, "experiment_summary.csv")
    feature_summary = read(cfg, "feature_summary.csv")
    hist_dist = read(cfg, "history_event_distribution.csv")

    # Key values for the narrative.
    train_overall = overall.filter(pl.col("split") == "train").row(0, named=True) if overall is not None else {}
    val_overall = overall.filter(pl.col("split") == "val").row(0, named=True) if overall is not None else {}
    train_size = by_size.filter(pl.col("split") == "train") if by_size is not None else None
    val_size = by_size.filter(pl.col("split") == "val") if by_size is not None else None
    top_assoc = assoc.head(8) if assoc is not None else None
    top_shift = shift.head(8) if shift is not None else None
    top_vif = vif.head(8) if vif is not None else None
    seg_fs = segments.filter(pl.col("segment") == "feed_size") if segments is not None else None
    seg_hist = segments.filter(pl.col("segment") == "history") if segments is not None else None
    seg_pos = segments.filter(pl.col("segment") == "positives") if segments is not None else None
    model_k30 = (
        ndcg_k.filter((pl.col("score") == "model") & (pl.col("k") == 30)).row(0, named=True)
        if ndcg_k is not None else {}
    )
    try:
        run_results = json.loads(
            (cfg["runs_dir"] / cfg["model_run"] / "results.json").read_text(encoding="utf-8")
        )
        model_val_full = float(run_results["val"]["ndcg"])
    except Exception:
        model_val_full = float("nan")
    best_exp = experiments.head(5) if experiments is not None else None

    L: list[str] = []
    L.append("# Avito ML Cup 2026 — анализ данных\n")
    L.append(f"_Сгенерировано из коммита `{commit}`. Все таблицы — в `analysis/outputs/csv/`, графики — в `analysis/outputs/figures/`._\n")
    L.append("_Краткие выводы: [conclusions.md](conclusions.md)._\n")
    L.append("> Детальная статистика train — по 40 из 512 шардов (245 542 ленты, 19,1 млн кандидатов). "
             "Val/test — полностью. Test-метки недоступны, поэтому test анализируется только по фичам и пересечениям.\n")

    L.append("## 0. TL;DR\n")
    L.append(f"- Позитивов в train **{train_overall.get('target_rate', 0)*100:.2f}%** (до сэмплинга), в val — **{val_overall.get('target_rate', 0)*100:.2f}%**; медиана — **1 позитив на ленту**.")
    L.append("- **Размер ленты — главный конфаундер:** в лентах 5–20 кандидатов target rate ~10%, в лентах 201–300 — ~0.8–1.1%.")
    L.append("- **Train и val/test — разные распределения:** в train больше маленьких лент, длиннее истории, выше positive rate; val и test ближе друг к другу.")
    L.append("- **В train сильный position bias:** 6,1% позитивов на позициях 0–9 против ~1% на 250–259; в val/test порядок случайный.")
    L.append("- **История — сильный сигнал**, но 14–15% событий без эмбеддинга, 1,1–1,4% лент с пустой историей.")
    L.append("- **Кандидат никогда не встречается в своей истории** (0/1000 лент) — точное совпадение `item_id` бесполезно.")
    L.append("- **65% val-айтемов и 53,5% test-айтемов** есть в train; пользователей — только 31,8% и 30,3%.")
    L.append("- **`category_id` — топ по gain, но приоры сдвинуты** train→val; это риск для private.")
    L.append("- **f1/f3 сильно коррелируют (0,798)**, f2 почти бесполезен, f4 меняет знак корреляции train→val.")
    L.append(f"- **Модель `lgb-hist-v1`:** val NDCG **{model_val_full:.4f}**, NDCG@30 **{model_k30.get('ndcg', float('nan')):.4f}**; ROC AUC **0.694**; лучший подтверждённый эксперимент — **blend-covis 0.37939**.")
    L.append("")

    # 1. Inventory
    L.append("## 1. Что лежит в датасете\n")
    L.append(md_table(inv))
    L.append(image(cfg, "01_split_sizes.png", "Размеры сплитов"))
    L.append(image(cfg, "02_memmap_size.png", "Размер memmap эмбеддингов"))
    L.append("\n### Схема\n")
    schema = read(cfg, "schema.csv")
    L.append(md_table(schema, max_rows=30))
    L.append("\n### Качество и пропуски\n")
    L.append(md_table(quality, max_rows=40))
    L.append(image(cfg, "15_feature_missingness.png", "Доля NaN по фичам (val)"))

    # 2. Target
    L.append("\n## 2. Target\n")
    L.append(md_table(overall))
    L.append("\n### Target rate по размеру ленты\n")
    L.append(md_table(by_size))
    L.append(image(cfg, "05_target_by_feed_size.png", "Target rate по размеру ленты (train)"))
    L.append(image(cfg, "07_target_by_feed_size_split.png", "Train vs val: размер ленты"))
    L.append("\n### Target rate по длине истории\n")
    L.append(md_table(by_hist))
    L.append(image(cfg, "06_target_by_history.png", "Target rate по длине истории (train)"))
    L.append(image(cfg, "08_target_by_history_split.png", "Train vs val: длина истории"))
    L.append("\n### Позитивы на ленту\n")
    L.append(image(cfg, "09_positives_per_feed.png", "Доля лент по числу позитивов (log scale)"))
    L.append("\n### Категории\n")
    L.append(md_table(by_cat.head(20)))
    L.append(image(cfg, "10_target_by_category.png", "Target rate по категориям"))
    L.append(image(cfg, "12_category_frequency.png", "Частоты категорий"))
    L.append("\n### По дням\n")
    L.append(image(cfg, "04_target_by_day.png", "Target rate по дням (train)"))

    # 3. Features
    L.append("\n## 3. Фичи\n")
    L.append(image(cfg, "11_f1_f5_histograms.png", "ECDF f1–f5: train vs val vs test"))
    L.append(image(cfg, "13_candidates_per_feed.png", "Кандидаты на ленту"))
    L.append(image(cfg, "14_history_length.png", "Длина истории"))
    L.append(image(cfg, "16_key_feature_histograms.png", "Ключевые фичи модели"))
    L.append("\n### Сводка по фичам (val, фрагмент)\n")
    if feature_summary is not None:
        val_fs = feature_summary.filter(pl.col("split") == "val").sort("nan_share", descending=True)
        L.append(md_table(val_fs, cols=["feature", "mean", "std", "p50", "max", "nan_share"], max_rows=20))

    L.append("\n### История: типы, источники, категории\n")
    if hist_dist is not None:
        for field in ("history__event_type", "history__event_source", "history__category_id"):
            part = (
                hist_dist.filter((pl.col("split") == "train") & (pl.col("field") == field))
                .sort("count", descending=True)
                .head(12)
            )
            L.append(f"**{field}**\n")
            L.append(md_table(part, cols=["value", "count", "share"], max_rows=12))
    L.append(image(cfg, "44_history_event_types.png", "Типы событий истории"))
    L.append(image(cfg, "45_history_event_sources.png", "Источники событий истории"))
    L.append(image(cfg, "46_history_categories.png", "Категории истории"))

    # 4. Correlations
    L.append("\n## 4. Корреляции и ассоциации\n")
    L.append("### Топ связей с target (val, сэмпл)\n")
    L.append(md_table(top_assoc, cols=["feature", "pearson", "spearman", "abs_pearson"], max_rows=15))
    L.append(image(cfg, "18_target_correlation.png", "Топ-20 |corr| с target"))
    L.append(image(cfg, "19_mutual_information.png", "Топ-20 по mutual information"))
    L.append(image(cfg, "17_corr_heatmap_top40.png", "Корреляционная матрица топ-40 фич"))
    L.append("\n### Коллинеарность (VIF)\n")
    L.append(md_table(top_vif, cols=["feature", "vif", "r2"], max_rows=15))
    L.append("> `cat_cnt` и `cat_cnt_t1..t10` линейно зависимы по построению: сумма событий по типам равна общему счёту. "
             "VIF для них практически бесконечен; для деревьев это не проблема, для линейных/нейросетевых моделей — да.\n")
    L.append(image(cfg, "20_vif.png", "VIF топ-20 без count-семейств (log10)"))

    # 5. Shift
    L.append("\n## 5. Сдвиг train / val / test\n")
    L.append(md_table(top_shift, cols=["feature", "ks_train_val", "ks_val_test", "psi_train_val", "psi_val_test"], max_rows=15))
    L.append(image(cfg, "21_shift_ks_train_val.png", "KS: train vs val"))
    L.append(image(cfg, "23_shift_distributions.png", "Распределения топ-4 сдвинутых фич"))
    L.append(image(cfg, "22_adversarial_importance.png", "Adversarial validation: важность фич"))
    if adv_auc is not None:
        L.append("\n**Adversarial AUC:**\n")
        L.append(md_table(adv_auc))
    L.append("> AUC ~0.87 train vs val и ~0.80 val vs test: сплиты различимы даже по фичам. "
             "Val — лучший доступный аналог test, но идеальной заменой не является.\n")

    # 6. Segments
    L.append("\n## 6. Сегменты\n")
    L.append("### NDCG по размеру ленты\n")
    L.append(md_table(seg_fs, cols=["bucket", "feeds", "target_rate", "ndcg", "ndcg_ci95_low", "ndcg_ci95_high"], max_rows=10))
    L.append(image(cfg, "24_ndcg_by_feed_size.png", "NDCG по размеру ленты"))
    L.append("\n### NDCG по длине истории\n")
    L.append(md_table(seg_hist, cols=["bucket", "feeds", "target_rate", "ndcg", "ndcg_ci95_low", "ndcg_ci95_high"], max_rows=10))
    L.append(image(cfg, "25_ndcg_by_history.png", "NDCG по длине истории"))
    L.append("\n### NDCG по числу позитивов\n")
    L.append(md_table(seg_pos, cols=["bucket", "feeds", "target_rate", "ndcg", "ndcg_ci95_low", "ndcg_ci95_high"], max_rows=10))
    L.append(image(cfg, "26_ndcg_by_positives.png", "NDCG по числу позитивов"))
    L.append(image(cfg, "27_ndcg_distribution.png", "Распределение NDCG по лентам"))
    L.append(image(cfg, "28_ndcg_vs_feed_size.png", "NDCG vs размер ленты"))

    # 7. Embeddings
    L.append("\n## 7. Эмбеддинги\n")
    L.append(md_table(emb, cols=["split", "rows", "dim", "value_mean", "value_std", "norm_median", "zero_vector_share"], max_rows=5))
    L.append(md_table(user_emb))
    L.append("\n### Косинусы по target\n")
    L.append(md_table(cos_t))
    L.append(md_table(hist_cos_t))
    L.append(image(cfg, "29_embedding_norms.png", "Нормы item-эмбеддингов"))
    L.append(image(cfg, "30_cosine_by_target.png", "User-item и history cosine по target"))
    L.append(image(cfg, "31_pca_item_embeddings.png", "PCA item-эмбеддингов"))
    L.append("\n### Ближайшие соседи\n")
    L.append(md_table(purity))
    L.append(image(cfg, "32_nn_category_purity.png", "Category purity nearest neighbours"))
    L.append("> Item-эмбеддинги — unit-векторы ×256: норма ~256 у всех, `cos ≈ dot / 65536`. "
             "Соседи в 78,8% случаев той же категории против 5,6% случайного baseline.\n")

    # 8. Model
    L.append("\n## 8. Модель\n")
    L.append(image(cfg, "33_feature_importance.png", "Feature importance (gain)"))
    L.append(image(cfg, "34_ndcg_at_k.png", "NDCG@k: модель vs выбранные бейзлайны"))
    L.append(md_table(ndcg_k.filter(pl.col("k").is_in([1, 10, 30])) if ndcg_k is not None else None,
                      cols=["score", "k", "ndcg", "ci95_low", "ci95_high"], max_rows=30))
    L.append(image(cfg, "35_positive_rank_cdf.png", "CDF ранга лучшего позитива"))
    L.append(image(cfg, "36_roc_curve.png", "ROC-кривая"))
    L.append(image(cfg, "37_score_distribution.png", "Распределение скора по target"))
    L.append(image(cfg, "38_permutation_importance.png", "Permutation importance для NDCG"))
    L.append("> Модель заметно лучше любого одиночного сигнала: NDCG@30 0.309 против 0.277 у `h_max` и 0.276 у `dot`/`cos`. "
             "Но ROC AUC всего 0.694 — скор плохо разделяет классы на уровне кандидата; выигрыш даёт именно внутрилентовое ранжирование.\n")

    # 9. Errors
    L.append("\n## 9. Ошибки\n")
    L.append(md_table(recall))
    L.append(image(cfg, "39_topk_recall.png", "Recall@k по позитивам"))
    L.append(image(cfg, "40_worst_feeds.png", "Худшие ленты (zoom по NDCG)"))
    L.append(image(cfg, "41_missed_positives.png", "Позитивы вне top-30"))
    L.append("> В top-1 попадает только 7,9% позитивов, в top-10 — 42,4%, в top-30 — 68,9%. "
             "Худшие ленты — крупные (201–300 кандидатов) с одним позитивом: именно там сосредоточен основной проигрыш.\n")

    # 10. Experiments
    L.append("\n## 10. Эксперименты\n")
    L.append(md_table(best_exp, cols=["experiment", "decision", "val_ndcg", "delta", "delta_ci95"], max_rows=15))
    L.append(image(cfg, "42_experiment_leaderboard.png", "Val NDCG по экспериментам"))
    L.append("\n### Модель vs простые скоры\n")
    L.append(md_table(comparison))
    L.append(md_table(deltas, cols=["baseline", "delta_mean", "ci95_low", "ci95_high", "wins", "losses", "ties"], max_rows=10))
    L.append(image(cfg, "43_model_vs_baselines.png", "Модель vs простые скоры @30"))

    # 11. Conclusions
    L.append("\n## 11. Выводы и рекомендации\n")
    L.append("1. **Основной сигнал — внутрилентовый контекст и история.** В важности модели доминируют `_dm`/`_rk`-версии f1/f5/h_max, а не сырые значения. Любую новую фичу проверять и в контекстной версии.\n")
    L.append("2. **Размер ленты надо учитывать везде.** Он одновременно меняет target rate, NDCG и состав test (39% лент >100 кандидатов). Все сравнения — по бакетам размера.\n")
    L.append("3. **`category_id` — потенциальная ловушка.** Он топ-1 по gain, но target rate по категориям сдвинут train→val; нужны сглаживание/удаление/проверка на private-подобной валидации.\n")
    L.append("4. **f1 и f3 дублируются (0,798).** Для деревьев это терпимо, для нейросетей — коллинеарность; f2 слабый, f4 нестабилен.\n")
    L.append("5. **История полезна, но разрежена.** `h_max`, `h_max_s1`, `h_max_samecat`, центроиды; редкие `h_max_t*`/`h_max_s*` — почти всегда NaN, не строить на них основную логику.\n")
    L.append("6. **Item-based сигналы переносятся лучше user-based:** 65% val-айтемов есть в train, пользователей — 32%. Item stats/covis оправданы; cold-start пользователей надо решать контентом и историей.\n")
    L.append("7. **Train/serve mismatch из-за негативов:** модель учится на ~32 кандидатах и 5,5% позитивов, а val — на ~96 и 1,6%. Стоит попробовать больше негативов/полные ленты для крупных feed_id и смотреть NDCG по размеру.\n")
    L.append("8. **Позиция — только для дебайасинга/сэмплинга.** `pos` как признак отклонён (H-002), усреднение по `pos` — inconclusive (H-007).\n")
    L.append("9. **Лучшее подтверждённое направление:** covis-признаки (0.3771) и блендинг (0.37939). Дальше — item stats + covis + бленд с CatBoost/NN, с проверкой по сегментам.\n")
    L.append("10. **Метрика шумная:** 14 423 ленты val, большинство — один позитив. Любой прирост <0.002–0.003 без CI считать недоказанным; смотреть парный bootstrap по лентам.\n")

    # 12. Artifacts
    L.append("\n## 12. Артефакты\n")
    L.append("### CSV\n")
    for path in sorted((cfg["output_dir"] / "csv").glob("*.csv")):
        L.append(f"- `{path.name}`")
    L.append("\n### Графики\n")
    for path in sorted((cfg["output_dir"] / "figures").glob("*.png")):
        L.append(f"- `{path.name}`")

    out = cfg["output_dir"] / "report" / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"report: {out}")

    if shutil.which("pandoc"):
        html = out.with_suffix(".html")
        subprocess.run(
            [
                "pandoc",
                str(out),
                "-f", "markdown",
                "-t", "html5",
                "--standalone",
                "--embed-resources",
                "--resource-path",
                f"{cfg['output_dir'] / 'report'}:{cfg['output_dir']}",
                "--css", str(REPO_ROOT / "analysis" / "report.css"),
                "--metadata", f"title={cfg.get('report_title', 'Data analysis')}",
                "-o", str(html),
            ],
            check=True,
        )
        print(f"html: {html}")


if __name__ == "__main__":
    main()
