"""Train HistorySASRec strictly on pre-split train histories (`timestamp < 2026-09-17` MSK).

    uv run --extra nn python tools/train_sasrec.py --out ../work/seq/sasrec_v1
"""
import argparse
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from avito_rank.core.paths import work_dir  # noqa: E402
from avito_rank.seq.trainer import train_sasrec  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: $AVITO_WORK_DIR/seq/sasrec_v1)")
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--batch-feeds", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--until", default="2026-09-17")
    parser.add_argument("--train-files", type=int, default=0)
    parser.add_argument("--repeat-window", type=int, default=8)
    parser.add_argument("--max-in-batch-neg", type=int, default=2048)
    parser.add_argument("--max-queue-neg", type=int, default=2048)
    parser.add_argument("--queue-capacity", type=int, default=8192)
    parser.add_argument("--hard-cat-frac", type=float, default=0.5)
    parser.add_argument("--cat-loss-weight", type=float, default=0.2)
    parser.add_argument("--no-cat-head", action="store_true")
    parser.add_argument("--use-item-adapter", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = args.out or (work_dir() / "seq" / "sasrec_v1")
    meta = train_sasrec(
        out,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        batch_feeds=args.batch_feeds,
        max_len=args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        use_cat_head=not args.no_cat_head,
        use_item_adapter=args.use_item_adapter,
        until=args.until,
        train_files=args.train_files,
        repeat_window=args.repeat_window,
        max_in_batch_neg=args.max_in_batch_neg,
        max_queue_neg=args.max_queue_neg,
        queue_capacity=args.queue_capacity,
        hard_cat_frac=args.hard_cat_frac,
        cat_loss_weight=args.cat_loss_weight,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup=args.warmup,
        workers=args.workers,
        device=args.device,
        amp=not args.no_amp,
        seed=args.seed,
    )
    print(f"best_step={meta['best_step']} best_val_ndcg={meta['best_val_ndcg']} out={out}")


if __name__ == "__main__":
    main()
