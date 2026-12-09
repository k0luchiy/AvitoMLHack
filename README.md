# Avito ML Cup 2026 — Personal Feed Ranking (`avito-rank`)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](pyproject.toml)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-brightgreen.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-343%20passing-success.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, hypothesis-driven ranking framework and multi-family neural/GBDT solution built for **Avito ML Cup 2026 — Personal Feed Ranking** (ODS.ai).

Given a user's recent interaction history (up to 256 events), 128-d dense user/item embeddings, and up to 300 pre-selected candidate listings per feed (`feed_id`), the system ranks candidates to maximize exact full-feed **NDCG**.

> **Highlights:** **+0.0392 Val NDCG** (`0.3533 → 0.3925`) and **+0.0366 Public LB** (`0.3461 → 0.3827`) over the official baseline, driven by **4 orthogonal model families** (custom dual-stream Transformer, decoupled 3-stage Transformer, heterogeneous Feed Graph, and GBDT), strict zero-leakage temporal validation, **91 formal hypotheses**, **212 config-driven experiments**, and **343 automated tests**.

---

## Table of Contents

- [Problem & Data Physics](#problem--data-physics)
- [Results Progression](#results-progression)
- [Solution Architecture](#solution-architecture)
- [What Worked & What Didn't](#what-worked--what-didnt)
- [Engineering & Experimentation Framework](#engineering--experimentation-framework)
- [Repository Structure](#repository-structure)
- [Quickstart & Reproduction](#quickstart--reproduction)
- [Documentation Map](#documentation-map)
- [License](#license)

---

## Problem & Data Physics

| Split | Feeds | Candidate Rows | Shards | Date Window | Candidate Pool & Order |
|---|---:|---:|---:|---|---|
| **Train** | 3,151,208 | 246,745,836 | 512 | Sep 06–14, Sep 17–19 | Production ranker top-300 with strong position bias |
| **Val** | 14,423 | 1,389,971 | 65 | Sep 22 & Sep 24 | Uniformly shuffled wider candidate pool (mirrors test) |
| **Test** | ~30k | 2,904,806 | — | Sep 26–29 | Uniformly shuffled (`~30%` public / `~70%` private by time) |

Early EDA (`analysis/`) uncovered several structural properties that shaped every architectural and validation decision:

1. **Train ≠ Val/Test Distribution Shift:** Train feeds are logged in production-ranker order (`6%` positive rate in positions `0–9` vs. `~1%` below) and come from a narrower top-300 pool; val and test are uniformly shuffled from a broader pool. Full `val` (14,423 feeds) with paired bootstrap 95% CIs is therefore the single source of truth.
2. **Temporal Cold-Start Drift:** Candidate overlap with train drops from **65.0% on val** (`35.0%` cold) to **53.5% on test** (`46.5%` cold), and only `~33%` of val/test users appear in train. Shard-based holdout overestimates collaborative coverage (`93%` vs. `65%`), so all collaborative statistics and co-visitation features use a **strict temporal holdout** (train rows `Sep 17–19` only see stats built strictly before `Sep 15`, matching the val gap at `61%` coverage).
3. **Simulated Temporal Aging (`aged-val`, H-025):** Because test is `7–10` days past train vs. `3–5` days for val, models are stress-tested by re-evaluating on `val` with artificially aged statistics (`cutoff < Sep 11` / `cf1-aged`) before ensembling or submission.
4. **History Truncation Mismatch:** Val/test histories cap event type 1 at `~100–109` events (`0.8%` > 114), whereas train allows up to `200` (`27.8%` > 114). Neural rankers apply `train_cap_t1` truncation during training to align history distributions.
5. **Hard Leakage Guards:** Raw `item_id`, `user_id`, `feed_id`, `timestamp`, and `embedding_idx` are banned from features (within-feed `item_id` rank correlates `r ≈ 0.41` with `pos` in train only). Missing embeddings use sentinel `-1`, safely masked via `loaders.gather` without ever indexing into memmaps.

---

## Results Progression

All decisions were made on full `val` (`14,423` feeds, exact `NDCG@all`, pessimistic tie-breaking matching the official evaluator) with 95% paired bootstrap confidence intervals and slice tracking (`feed_size`, `history_len`, `n_pos`, `cold_frac`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ndcg-progression-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ndcg-progression-light.svg">
  <img alt="Full Validation NDCG Progression Across Model Families" src="docs/assets/ndcg-progression-dark.svg" width="100%">
</picture>

| Stage / Experiment | Model Family | Val NDCG | NDCG@10 | Aged-Val NDCG | Public LB | Key Takeaway |
|---|---|---:|---:|---:|---:|---|
| Official Baseline | CatBoost (no history) | 0.3533 | — | — | 0.3461 | Ignores user interaction history |
| `E-20261113-lgb-hist-v1` | LightGBM (`v1` history + context) | 0.3683 | — | — | — | +0.0150 from cosine history & within-feed context |
| `E-20261124-lgb-item-stats-full` | LightGBM + temporal `item_stats` | 0.3742 | — | — | — | Strict time-holdout CTR & mean rank stats |
| `E-20261124-lgb-covis-full` | LightGBM + `cf1` co-visitation | 0.3794 | 0.2547 | — | — | +0.0052 from sparse user-item co-visitation |
| `E-20261124-blend-top3` | GBDT Ensemble (LGBM + CatBoost) | 0.3795 | 0.2550 | 0.3773 | — | Tabular ceiling (`~0.380`); `−0.0023` aging drop |
| `E-20261125-stage2-top3-400` | 5-fold OOF Stage-2 (over GBDT) | 0.3807 | — | — | — | Residual OOF stacking on val |
| `E-20261128-nn-feed-graph-h074-fast-finetune` | **FeedGraphRanker** (v2 PLE, 2-phase) | 0.3851 | 0.2621 | 0.3844 | 0.3776 | Breaks GBDT ceiling; strongest on `history=0` (`0.3748`) |
| `E-20261201-fg-h074-ft-lambda` | **FeedGraphRanker** (+ LambdaNDCG) | 0.3858 | — | — | — | Best single graph ranker |
| `E-20261129-decoupled-lambda-ndcg` | **DecoupledTransformerRanker** | 0.3877 | 0.2664 | 0.3866 | — | Strong #2 family (`+0.00108` LOO gain in blend) |
| `E-20261129-solo-pretrain` | **SoloTransformerRanker** (content only) | 0.3850 | 0.2633 | **0.3850** | — | Zero tabular stats → **0.0000 aging drop** |
| `E-20261130-solo-finetune-v2` | **SoloTransformerRanker** (2-phase) | 0.3910 | 0.2708 | 0.3902 | 0.3815 | Best single model (`101–300`: `0.2857`, `recall@30`: `0.428`) |
| `E-20261202-solo-ft-fast256` | **SoloTransformerRanker** (fast B=256) | 0.3910 | — | — | — | Matches full run in **2.24 h** (`6.6×` speedup) |
| `E-20261130-blend-all-diverse` | 4-Family Linear z-Score Blend (6 models) | 0.3920 | 0.2722 | 0.3914 | 0.3824 | Lifts `history=0` by `+0.0112` over Solo alone |
| `E-20261130-blend-all-diverse-sid2` | 4-Family Blend + RQ-KMeans `sid2` | 0.3922 | 0.2724 | 0.3915 | 0.3824 | Best pure linear blend (cold-start boost) |
| `E-20261130-stage2-all-diverse` | **5-Fold OOF Stage-2 over 4-Family Blend** | 0.3923 | 0.2725 | **0.3920** | **0.3827** | **Best Public LB & Aged-Val** (only `−0.00028` aging drop) |
| `E-20261203-blend-all-diverse-cv` | 4-Family Blend + 5-fold Val-CV Solo | **0.3925** | **0.2727** | 0.3915 | — | **Highest Full Val NDCG** (`+0.0392` over baseline) |

---

## Solution Architecture

```mermaid
flowchart TB
    Raw["Raw Parquet Shards + 128d Memmap Embeddings<br/>(zero-leakage -1 masking, no raw IDs)"]

    subgraph Features["Immutable Versioned Artifacts ($AVITO_WORK_DIR)"]
        F1["Feature Blocks v1<br/>(user_item, history_similarity,<br/>history_category, candidate_set)"]
        F2["Temporal Holdout Stats<br/>(item_stats < Sep 15, covis cf1,<br/>RQ-KMeans Semantic IDs sid2)"]
        F3["Streaming Feed Loader<br/>(spawn workers, length bucketing,<br/>train_cap_t1, multi-window)"]
    end

    Raw --> F1 & F2 & F3

    subgraph Models["4 Orthogonal Model Families (within-feed Spearman 0.81–0.88)"]
        M1["SoloTransformerRanker<br/>Dual-stream content + collab<br/>Val 0.3910"]
        M2["DecoupledTransformerRanker<br/>3-stage History -> Cross -> Set<br/>Val 0.3877"]
        M3["FeedGraphRanker<br/>Heterogeneous U/H/C/Cat Graph<br/>Val 0.3858"]
        M4["GBDT Anchor<br/>LightGBM + CatBoost YetiRank + sid2<br/>Val 0.3795"]
    end

    F1 & F2 --> M4
    F2 & F3 --> M1 & M2 & M3

    Blend["A Priori Within-Feed z-Score Blend<br/>45% Solo + 10% Solo-Pre + 25% Decoupled + 10% FeedGraph + 10% GBDT<br/>Val 0.3920–0.3925"]
    Stage2["5-Fold User-Grouped OOF Stage-2 LightGBM<br/>Residual correction via init_from<br/>Val 0.3923 | Aged-Val 0.3920 | Public LB 0.3827"]
    Sub["Validated Test Submission<br/>(tools/predict.py + validate_submission.py)"]

    M1 & M2 & M3 & M4 --> Blend --> Stage2 --> Sub
```

### The 4 Orthogonal Model Families

Pairwise mean within-feed Spearman correlations across validation feeds confirm genuine architectural diversity (`0.812` between `Solo` and `GBDT`, `0.871` between `Solo` and `FeedGraph`, `0.885` between `Solo` and `Decoupled`):

1. **`SoloTransformerRanker`** (`src/avito_rank/nn/solo_transformer.py`) — *Best single ranker (`0.3910` val)*
   - **Two-phase training:** Phase 1 trains a pure-content backbone on `2.39M` early feeds (`Sep 06–16`, zero collaborative stats → `0.3850` val with `0.0000` temporal aging loss); Phase 2 fine-tunes with `0.2×` backbone LR on `Sep 17–19` with strict holdout collaborative features.
   - **Disentangled two-stream score:** `s_final = s_content + coverage_gate * delta_collab` with an auxiliary content loss (`aux_content_weight=0.2`) and aging-aware independent dropout (`cf_dropout=0.35`, `it_dropout=0.20`) plus on-the-fly within-feed `_dm`/`_rk` recomputation.
   - **Core modules:** `UserCandFusion` (multi-subspace bilinear `(c, u)` + FiLM modulation to prevent `history=0` collapse), `DynamicIntentRouter` (`K=12` learnable multi-interest slots compressing variable-length histories), `SoftPairPooling` + `EventConditionedCrossLayer` (edge biases over cosine, same-category, log recency bucket, event type, event source; hybrid Softmax/HSTU heads), `DualScaleSetLayer` (local intra-category + global feed heads), trained with `listwise_lambda_ndcg`.

2. **`DecoupledTransformerRanker`** (`src/avito_rank/nn/decoupled.py`) — *Proven #2 ensemble contributor (`0.3877` val)*
   - Decouples the ranking pipeline into three clean stages without category hub bottlenecks: (1) `HistoryEncoder([U | H])` encodes user and history independently of candidates, (2) `SoftPairPooling` + Cross-Attention (`C → [U | H]`) scores candidates against history without candidate-candidate interference, and (3) Set-Attention (`C ↔ C`) models listwise competition.
   - Delivers `+0.00108` (`[+0.00022, +0.00199]`) leave-one-family-out gain inside the full 6-model ensemble.

3. **`FeedGraphRanker`** (`src/avito_rank/nn/feed_graph.py`) — *Strongest empty-history specialist (`0.3858` val; `history=0: 0.3748`)*
   - Builds an inductive heterogeneous graph per feed with four node types (`USER`, `HISTORY`, `CANDIDATE`, and up to 54 active `CATEGORY` hubs), typed attention with learned cosine/same-category/recency edge biases, `RMSNorm` + `SwiGLU`, and `PiecewiseLinearEncoder` (PLE-16) for tabular features.

4. **GBDT Family (`LightGBM` + `CatBoost YetiRank` + `RQ-KMeans` Semantic IDs)** (`src/avito_rank/models/`, `src/avito_rank/features/`) — *Cold-start & empty-history anchor (`0.3795` val)*
   - 127 tabular features combining user-item similarities, multi-scale history aggregations, within-feed percentile ranks and mean deviations (`_rk`, `_dm`), time-holdout item stats, sparse co-visitation (`cf1`), and inductive `RQ-KMeans` Semantic ID cluster statistics (`sid2`, which adds `+0.0338` NDCG on heavily cold feeds with `cold_frac ≥ 0.70`).

### Ensembling & OOF Stage-2 Stacking

- **Tie-free within-feed z-score blending** (`src/avito_rank/training/blend.py`): combines model predictions using fixed a priori weights (no val weight overfitting), boosting cold-start feeds (`+0.0026…+0.0032`) and empty-history feeds (`+0.0112` over Solo alone).
- **5-fold user-grouped OOF Stage-2 LightGBM** (`src/avito_rank/training/cv.py`): learns a small residual correction on top of the blend score via `init_from`. Crucially, its gain *widens* under temporal aging (`+0.00030` on full val → **`+0.00062` on aged-val**, losing only `−0.00028` when stats are aged vs. `−0.00226` for GBDT).

---

## What Worked & What Didn't

Rigorous hypothesis testing (`HYPOTHESES.md`) with pre-registered criteria and paired bootstrap CIs saved significant engineering effort by closing unproductive directions early:

| What Worked (Confirmed) | What Didn't Work (Rejected / Closed via Ablation) |
|---|---|
| **Raw 128d neural rankers** (`Solo`, `Decoupled`, `FeedGraph`) breaking the `0.380` GBDT ceiling by `+0.011` | **Position-as-feature / PAL / Unbiased LambdaRank** (`H-002`, `H-007`, `H-019`, `H-084`) — train→val shift is *candidate pool composition*, not just click exposure |
| **2-phase content pretrain → disentangled collab finetune** (`+0.0068` over 1-phase `Solo`, minimal temporal aging) | **Hard negative mining & viewed-only negatives** (`H-016`, `H-020`) — narrowed train distribution further away from shuffled val (`−0.005` to `−0.016`) |
| **Temporal holdout co-visitation (`cf1`) & item stats** (`+0.0056` on GBDT, zero leakage) | **2-hop content diffusion (`gd1`), daily depletion (`itd1`), SASRec scalars (`H-072`), TabM (`H-064`)** — redundant with `cf1` and neural backbones |
| **`listwise_lambda_ndcg` loss** (`+0.0016` on `Decoupled`, stronger `101–300` recall@30) | **Top-30 pairwise tournament reranker (`H-066`) & residual error corrector (`H-087`)** — degraded or flat under strict OOF / aged-val checks |
| **Per-feed `attention_budget` + length bucketing + scaled EMA (`ema**k`)** (`2.9×–6.6×` GPU speedup with identical NDCG) | **Graph edge/node dropout & windowing (`H-082`)** — hurt `history=0` without improving long feeds (`101–300`) |

---

## Engineering & Experimentation Framework

Beyond competition modeling, `avito-rank` was built as a reproducible ML engineering platform:

- **Config-as-Experiment (`configs/E-YYYYMMDD-slug/`):** Zero duplicated training scripts. Every experiment consists of a minimal Python `config.py` inheriting `_base_/*.py` or a parent experiment, plus a structured `README.md` with pre-registered hypothesis and success criteria.
- **Registry Architecture (`src/avito_rank/core/registry.py`):** Feature blocks (`@FEATURES.register`), models (`@MODELS.register`), ranking losses (`@LOSSES.register`), and training hooks (`@HOOKS.register`) plug into a single CLI (`tools/train.py`).
- **Automated Scientific Ledger (`HYPOTHESES.md`):** `tools/train.py` writes evaluation metrics, slice breakdowns, and paired bootstrap 95% CIs directly into each experiment's `README.md` and regenerates the summary table in `HYPOTHESES.md`. Smoke runs (`--set ...`) isolate outputs to `<id>__smoke/` without touching tracked docs. Repository consistency is enforced by `tests/test_hypotheses.py`.
- **Immutable Versioned Feature Caches:** `tools/build_features.py` records manifests per feature version; new blocks attach cleanly via `data.extra_feature_versions` without recomputing base caches. Tabular training uses shard-by-shard `lean=True` float32 loading to stay within RAM budgets.
- **Cluster & Experiment Tracking:** `tools/launch.py` executes identical commands across `local`, `srun`, and `sbatch` (Slurm) with `--dry-run` preview. `tools/mlflow_sync.py` treats local run folders (`$AVITO_WORK_DIR/runs/`) as the source of truth and idempotently mirrors runs to MLflow whenever a server is available.
- **343 Unit & Integration Tests (`tests/`):** Covers exact metric parity, `-1` embedding masking, temporal holdout leakage checks, feature determinism, permutation invariance and NaN safety of all neural rankers, checkpoint/resume, `aged-val` overrides, CV/OOF pipelines, submission validation, and hypothesis registry integrity.

---

## Repository Structure

```text
AvitoMLHack/
├── src/avito_rank/                 # Core Python package
│   ├── core/                       # Config inheritance & --set overrides, registries, frontmatter, paths
│   ├── loaders/                    # Parquet shard readers & safe memmap embedding gather (-1 masking)
│   ├── features/                   # Versioned FeatureBlocks, within-feed context (_rk/_dm), item_stats,
│   │                               # item_daily, user_cat_stats, covis (cf1), gd1, RQ-KMeans sid, tabular
│   ├── models/                     # RankingModel ABC, LightGBM, CatBoost, Kumo-ICL, CVEnsemble
│   ├── nn/                         # PyTorch rankers: SoloTransformerRanker, DecoupledTransformerRanker,
│   │                               # FeedGraphRanker, MonoTransformerRanker, NNRanker, TabM, PLE, streaming DataLoader
│   ├── seq/                        # Causal HistorySASRec sequential encoder & feature exporter
│   ├── losses/                     # ListMLE, ListMLE-pos, listwise softmax, BCE, LambdaNDCG, hybrid
│   ├── metrics/                    # Exact NDCG / NDCG@k, recall@k, paired bootstrap CI, residual eval
│   ├── hooks/                      # Logger, EarlyStopping, offline-safe MLflow hook
│   ├── predictors/                 # Split scoring (GBDT/NN/blend/CV/residual) & submission validator
│   ├── tracking/                   # MLflow sync & HYPOTHESES.md generator/validator
│   └── training/                   # Unified runners: GBDT, NN (2-phase/val-CV), CV/Stage2, blend,
│                                   # TabM, tournament, residual, uncertainty/risk, aux pretrain (H-088..H-091)
├── configs/                        # 212 tracked experiments (E-YYYYMMDD-slug/) + _base_/ + _template_/
├── tools/                          # Thin CLI entrypoints (train, predict, launch, build_*, compare_val, ...)
├── tests/                          # 343 pytest unit & end-to-end tests
├── analysis/                       # Reproducible EDA, distribution shift diagnostics & NDCG error anatomy
├── docs/                           # Detailed architecture briefs, Slurm/MLflow guides & sprint analyses
├── research/                       # Public literature review of Avito RecSys production systems
├── hack_docs/ & hack_materials/    # Competition specification, metric docs & official baseline reference
├── HYPOTHESES.md                   # Complete ledger of 91 hypotheses & experiment outcomes
├── AGENTS.md & CONTRIBUTING.md     # Engineering contract, anti-leakage rules & workflow guide
└── pyproject.toml / uv.lock        # Reproducible uv environment with optional extras
```

---

## Quickstart & Reproduction

### 1. Installation & Tests

The full test suite runs locally on synthetic data without requiring the 20 GB competition dataset:

```bash
git clone https://github.com/k0luchiy/AvitoMLHack.git
cd AvitoMLHack

# Install base + dev dependencies (add --extra nn for PyTorch, --extra catboost, --extra mlflow as needed)
uv sync --extra dev --extra nn
uv run pytest
```

### 2. Data & Environment Setup

> **Note on Competition Data:** Per Avito ML Cup 2026 rules (§10.4), raw competition datasets are not distributed in this repository. To reproduce full training runs, place the extracted dataset in `$AVITO_DATA_DIR` (see `hack_materials/dataset/README.md` for expected directory layout).

```bash
export AVITO_DATA_DIR=/path/to/competition
export AVITO_WORK_DIR=/path/to/work        # feature caches, model runs, and submissions
```

### 3. Feature Caches & Temporal Holdout Artifacts

```bash
# Base versioned feature cache (v1)
uv run python tools/build_features.py --split val
uv run python tools/build_features.py --split test
uv run python tools/build_features.py --split train --workers 14

# Temporal holdout item stats & co-visitation (train rows >= Sep 17 only see history < Sep 15)
uv run python tools/build_item_stats.py --until 2026-09-15
uv run python tools/build_covis.py --version cf1 --until 2026-09-15 --train-from 2026-09-17 --train-files 512
```

### 4. Training, Stress-Testing & Inference

```bash
# Fast isolated smoke run (writes to runs/<id>__smoke/, does not modify README)
uv run python tools/train.py configs/E-20261124-lgb-covis-full/config.py \
  --set data.train_files=3 model.num_boost_round=200

# Full training (GBDT, Neural Ranker, Blend, or 5-fold OOF Stage-2 via the same entrypoint)
uv run python tools/train.py configs/E-20261130-solo-finetune-v2/config.py
uv run python tools/train.py configs/E-20261130-blend-all-diverse/config.py
uv run python tools/train.py configs/E-20261130-stage2-all-diverse/config.py

# Temporal aging stress test (aged-val, H-025) & paired bootstrap comparison
uv run python tools/predict.py configs/E-20261130-stage2-all-diverse/config.py \
  --split val --oof --output "$AVITO_WORK_DIR/aged_stage2.parquet" \
  --set data.eval_item_stats_until=2026-09-11 'data.extra_feature_versions=["cf1-aged"]'
uv run python tools/compare_val.py E-20261130-blend-all-diverse E-20261130-stage2-all-diverse

# Generate & automatically validate a test submission
uv run python tools/predict.py configs/E-20261130-stage2-all-diverse/config.py

# Run on a Slurm cluster without changing configs
.venv/bin/python tools/launch.py sbatch -p <partition> --gres=gpu:1 --mem=32G -t 06:00:00 -- \
  tools/train.py configs/E-20261202-solo-ft-fast256/config.py
```

---

## Documentation Map

Internal research notes, experiment READMEs, and hypothesis logs are written in Russian:

| Document | Contents |
|---|---|
| [`HYPOTHESES.md`](HYPOTHESES.md) | Auto-generated summary table and detailed logs for all 91 hypotheses |
| [`docs/architecture.md`](docs/architecture.md) | Full system architecture, data flow, extension points, and verified data facts |
| [`docs/final-sprint-plan.md`](docs/final-sprint-plan.md) | Final model comparison, correlation matrix, LOO family analysis, and `aged-val` audit |
| [`docs/solo-transformer-architecture-brief.md`](docs/solo-transformer-architecture-brief.md) | Deep-dive architectural brief behind `SoloTransformerRanker` |
| [`docs/feed-graph-architecture.md`](docs/feed-graph-architecture.md) | Heterogeneous `FeedGraphRanker` design and ablations |
| [`docs/fast-experiments.md`](docs/fast-experiments.md) | Per-feed `attention_budget` optimization, hyperparameter scaling (`ema**k`), and 3-stage screening |
| [`docs/slurm.md`](docs/slurm.md) & [`docs/mlflow.md`](docs/mlflow.md) | Slurm cluster launcher and offline-first MLflow mirroring |
| [`analysis/README.md`](analysis/README.md) | Reproducible EDA, train/val/test shift analysis, and NDCG error anatomy |
| [`research/README.md`](research/README.md) | Synthesis of Avito's public production RecSys architecture |
| [`AGENTS.md`](AGENTS.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md) | Development workflow, anti-leakage contract, and PR standards |

---

## License

This project is released under the [MIT License](LICENSE).
