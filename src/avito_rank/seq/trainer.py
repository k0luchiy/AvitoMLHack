"""All-position InfoNCE training and zero-shot validation for HistorySASRec (Track 2, Step 2.2)."""
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..loaders.embeddings import gather, load_embeddings
from ..loaders.reader import impression_files
from ..metrics import ndcg_report
from .data import HISTORY_COLUMNS, PreSplitHistoryStream, collate_history_rows, prepare_oldest_first
from .sasrec import HistorySASRec, ITEM_DIM, N_CATEGORY


class NegativeRingBuffer:
    """Fixed-capacity ring buffer of recent valid `(item_id, category_id, item_emb)` for hard/in-batch InfoNCE."""

    def __init__(self, capacity: int = 8192, dim: int = ITEM_DIM):
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.item_ids = np.zeros(self.capacity, dtype=np.int32)
        self.categories = np.zeros(self.capacity, dtype=np.int16)
        self.embs = np.zeros((self.capacity, self.dim), dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def push(self, item_ids: np.ndarray, categories: np.ndarray, embs: np.ndarray) -> None:
        n = len(item_ids)
        if not n or self.capacity <= 0:
            return
        if n >= self.capacity:
            item_ids = item_ids[-self.capacity :]
            categories = categories[-self.capacity :]
            embs = embs[-self.capacity :]
            n = self.capacity
        end = self.cursor + n
        if end <= self.capacity:
            self.item_ids[self.cursor : end] = item_ids
            self.categories[self.cursor : end] = categories
            self.embs[self.cursor : end] = embs
        else:
            first = self.capacity - self.cursor
            self.item_ids[self.cursor :] = item_ids[:first]
            self.categories[self.cursor :] = categories[:first]
            self.embs[self.cursor :] = embs[:first]
            rem = n - first
            self.item_ids[:rem] = item_ids[first:]
            self.categories[:rem] = categories[first:]
            self.embs[:rem] = embs[first:]
        self.cursor = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(
        self,
        batch_cats: np.ndarray,
        n_total: int,
        hard_cat_frac: float = 0.5,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.size == 0 or n_total <= 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int16),
                np.empty((0, self.dim), dtype=np.float32),
            )
        rng = rng or np.random.default_rng()
        ids = self.item_ids[: self.size]
        cats = self.categories[: self.size]
        embs = self.embs[: self.size]

        chosen = []
        n_hard = min(int(round(n_total * hard_cat_frac)), self.size)
        if n_hard > 0 and len(batch_cats):
            same_cat = np.flatnonzero(np.isin(cats, np.unique(batch_cats)))
            if len(same_cat):
                take = min(n_hard, len(same_cat))
                chosen.append(rng.choice(same_cat, size=take, replace=False))
        chosen_idx = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
        need = min(n_total, self.size) - len(chosen_idx)
        if need > 0:
            if len(chosen_idx):
                avail = np.ones(self.size, dtype=bool)
                avail[chosen_idx] = False
                pool = np.flatnonzero(avail)
            else:
                pool = np.arange(self.size)
            if len(pool):
                extra = rng.choice(pool, size=min(need, len(pool)), replace=False)
                chosen_idx = np.concatenate([chosen_idx, extra])
        return ids[chosen_idx], cats[chosen_idx], embs[chosen_idx]


def _unique_batch_items(batch: dict[str, np.ndarray], max_items: int, rng: np.random.Generator):
    valid = (batch["h_emb_idx"] >= 0) & (batch["h_item_id"] > 0)
    if not valid.any():
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16), np.empty((0, ITEM_DIM), dtype=np.float32)
    ids = batch["h_item_id"][valid]
    cats = batch["h_category"][valid]
    embs = batch["h_emb"][valid]
    _, first = np.unique(ids, return_index=True)
    if len(first) > max_items:
        first = rng.choice(first, size=max_items, replace=False)
    return ids[first], cats[first], embs[first]


def compute_all_position_infonce(
    model: HistorySASRec,
    batch: dict[str, np.ndarray | torch.Tensor],
    ring_buffer: NegativeRingBuffer | None,
    device: torch.device,
    amp: bool,
    *,
    max_in_batch_neg: int = 2048,
    max_queue_neg: int = 2048,
    hard_cat_frac: float = 0.5,
    query_chunk: int = 2048,
    cat_loss_weight: float = 0.2,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute all-position causal next-item InfoNCE + optional category CE loss for one history batch."""
    rng = rng or np.random.default_rng()
    batch_np = {k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    h_emb = torch.as_tensor(batch_np["h_emb"]).to(device, non_blocking=True)
    h_missing = torch.as_tensor(batch_np["h_missing"]).to(device, non_blocking=True)
    h_cat = torch.as_tensor(batch_np["h_category"]).to(device, non_blocking=True)
    h_type = torch.as_tensor(batch_np["h_type"]).to(device, non_blocking=True)
    h_src = torch.as_tensor(batch_np["h_source"]).to(device, non_blocking=True)
    valid_target = torch.as_tensor(batch_np["valid_target"]).to(device, non_blocking=True)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        seq_vec, cat_logits = model.encode_sequence(h_emb, h_missing, h_cat, h_type, h_src)

    q_mask = valid_target
    q_vecs = seq_vec[:, :-1][q_mask].float()  # [Q, 128]
    mask_np = batch_np["valid_target"]
    tgt_ids_np = batch_np["h_item_id"][:, 1:][mask_np]
    tgt_cats_np = batch_np["h_category"][:, 1:][mask_np]
    tgt_embs_np = batch_np["h_emb"][:, 1:][mask_np]

    tgt_ids = torch.as_tensor(tgt_ids_np, dtype=torch.int64).to(device, non_blocking=True)
    tgt_cats = torch.as_tensor(tgt_cats_np, dtype=torch.int64).to(device, non_blocking=True)
    tgt_embs = torch.as_tensor(tgt_embs_np, dtype=torch.float32).to(device, non_blocking=True)

    in_ids, in_cats, in_embs = _unique_batch_items(batch_np, max_in_batch_neg, rng)
    if ring_buffer is not None:
        q_ids, q_cats, q_embs = ring_buffer.sample(tgt_cats_np, max_queue_neg, hard_cat_frac=hard_cat_frac, rng=rng)
        neg_ids_np = np.concatenate([in_ids, q_ids])
        neg_cats_np = np.concatenate([in_cats, q_cats])
        neg_embs_np = np.concatenate([in_embs, q_embs], axis=0) if len(in_embs) or len(q_embs) else in_embs
    else:
        neg_ids_np, neg_cats_np, neg_embs_np = in_ids, in_cats, in_embs

    neg_ids = torch.as_tensor(neg_ids_np, dtype=torch.int64).to(device, non_blocking=True)
    neg_cats = torch.as_tensor(neg_cats_np, dtype=torch.int64).to(device, non_blocking=True)
    neg_embs = torch.as_tensor(neg_embs_np, dtype=torch.float32).to(device, non_blocking=True)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        pos_vecs = model.encode_candidates(tgt_embs, tgt_cats).float()
        neg_vecs = model.encode_candidates(neg_embs, neg_cats).float() if len(neg_embs) else pos_vecs[:0]

    scale = model.temperature_scale()
    n_queries = q_vecs.shape[0]
    info_losses = []
    for start in range(0, n_queries, query_chunk):
        end = min(start + query_chunk, n_queries)
        qv = q_vecs[start:end]
        pv = pos_vecs[start:end]
        qid = tgt_ids[start:end]
        pos_logit = (qv * pv).sum(dim=-1, keepdim=True)
        if len(neg_vecs):
            neg_logit = qv @ neg_vecs.T
            # False-negative mask: never penalize true target item appearing in negative bank.
            false_neg = (qid[:, None] > 0) & (qid[:, None] == neg_ids[None, :])
            # A finite floor, not -inf: -inf * scale in the backward pass gives 0 * inf = NaN
            # for the learned temperature and poisons every parameter after the first step.
            neg_logit = neg_logit.masked_fill(false_neg, -1e9)
            logits = torch.cat([pos_logit, neg_logit], dim=1) * scale
        else:
            logits = pos_logit * scale
        labels = torch.zeros(end - start, device=device, dtype=torch.long)
        info_losses.append(F.cross_entropy(logits, labels, reduction="sum"))

    infonce_loss = torch.stack(info_losses).sum() / max(n_queries, 1)
    total_loss = infonce_loss
    cat_loss_val = 0.0
    if model.use_cat_head and cat_logits is not None and cat_loss_weight > 0:
        q_cat_logits = cat_logits[:, :-1][q_mask].float()
        cat_targets = (tgt_cats + 128).clamp(0, N_CATEGORY - 1)
        cat_loss = F.cross_entropy(q_cat_logits, cat_targets)
        total_loss = total_loss + cat_loss_weight * cat_loss
        cat_loss_val = float(cat_loss.detach().item())

    if ring_buffer is not None and len(in_ids):
        ring_buffer.push(in_ids, in_cats, in_embs)

    stats = {
        "loss": float(total_loss.detach().item()),
        "infonce_loss": float(infonce_loss.detach().item()),
        "cat_loss": cat_loss_val,
        "tau": float((1.0 / scale).detach().item()),
        "queries": int(n_queries),
        "negatives": int(len(neg_ids)),
    }
    return total_loss, stats


def _val_recall30_large_single(feed: np.ndarray, score: np.ndarray, target: np.ndarray) -> dict[str, float]:
    order = np.lexsort((target, -score, feed))
    f = feed[order]
    t = target[order]
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(f)])
    pos = np.add.reduceat(t.astype(np.int64), starts)
    rank = 1 + np.arange(len(f)) - np.repeat(starts, sizes)
    best_rank = np.minimum.reduceat(np.where(t == 1, rank, len(f) + 1), starts)
    mask = (sizes >= 101) & (sizes <= 300) & (pos == 1)
    if not mask.any():
        return {"feeds": 0, "recall30": 0.0}
    return {"feeds": int(mask.sum()), "recall30": float((best_rank[mask] <= 30).mean())}


def compute_val_baselines(val_files: list[Path]) -> dict[str, dict]:
    """Compute zero-shot simple cosine baselines on full val once (cos_user_item, last_event, mean, max)."""
    table = load_embeddings("val")
    all_feeds, all_targets = [], []
    b_user, b_last, b_mean, b_max = [], [], [], []
    for path in val_files:
        df = pl.read_parquet(
            path,
            columns=[
                "feed_id",
                "user_embedding",
                "item_id__embedding_idx",
                "target",
                "history__item_id__embedding_idx",
            ],
        )
        for row in df.iter_rows(named=True):
            c_idx = np.asarray(row["item_id__embedding_idx"], dtype=np.int32)
            c_emb, c_ok = gather(table, c_idx)
            c_norm = np.linalg.norm(c_emb, axis=1, keepdims=True)
            c_unit = np.divide(c_emb, np.maximum(c_norm, 1e-12), where=c_ok[:, None], out=np.zeros_like(c_emb))

            u = np.asarray(row["user_embedding"], dtype=np.float32)
            u_norm = float(np.linalg.norm(u))
            u_unit = u / max(u_norm, 1e-12) if u_norm > 0 else np.zeros_like(u)
            s_user = np.where(c_ok & (u_norm > 0), c_unit @ u_unit, -2.0)

            h_idx = np.asarray(row["history__item_id__embedding_idx"], dtype=np.int32)
            valid_h = h_idx[h_idx >= 0]
            if len(valid_h) > 0:
                h_emb, _ = gather(table, valid_h)
                h_norm = np.linalg.norm(h_emb, axis=1, keepdims=True)
                h_unit = h_emb / np.maximum(h_norm, 1e-12)
                sims = c_unit @ h_unit.T
                s_last = np.where(c_ok, sims[:, 0], -2.0)
                s_mean = np.where(c_ok, sims.mean(axis=1), -2.0)
                s_max = np.where(c_ok, sims.max(axis=1), -2.0)
            else:
                zeros = np.full(len(c_idx), -2.0, dtype=np.float32)
                s_last, s_mean, s_max = zeros, zeros, zeros

            n = len(c_idx)
            all_feeds.append(np.full(n, row["feed_id"], dtype=np.int64))
            all_targets.append(np.asarray(row["target"], dtype=np.int8))
            b_user.append(s_user.astype(np.float32))
            b_last.append(s_last.astype(np.float32))
            b_mean.append(s_mean.astype(np.float32))
            b_max.append(s_max.astype(np.float32))

    feed = np.concatenate(all_feeds)
    target = np.concatenate(all_targets)
    out = {}
    for name, arr in (
        ("cos_user_item", b_user),
        ("cos_last_event", b_last),
        ("cos_mean_history", b_mean),
        ("cos_max_history", b_max),
    ):
        score = np.concatenate(arr)
        out[name] = {**ndcg_report(feed, score, target), "large_single": _val_recall30_large_single(feed, score, target)}
    return out


@torch.inference_mode()
def evaluate_val_zeroshot(
    model: HistorySASRec,
    val_files: list[Path],
    batch_feeds: int = 256,
    device: torch.device | str = "cuda",
    amp: bool = True,
) -> dict:
    """Evaluate zero-shot `cos(seq_vec_last, cand_vec)` on full val."""
    dev = torch.device(device)
    model.eval()
    table = load_embeddings("val")
    all_feeds, all_targets, all_scores = [], [], []

    for path in val_files:
        df = pl.read_parquet(
            path,
            columns=[
                "feed_id",
                "category_id",
                "item_id__embedding_idx",
                "target",
                *HISTORY_COLUMNS,
            ],
        )
        rows = [
            prepare_oldest_first(ids, cat, et, es, idx, model.max_len)
            for ids, cat, et, es, idx in zip(*(df[c].to_list() for c in HISTORY_COLUMNS))
        ]
        feed_ids = df["feed_id"].to_numpy()
        c_cats_list = df["category_id"].to_list()
        c_idx_list = df["item_id__embedding_idx"].to_list()
        targets_list = df["target"].to_list()

        for start in range(0, len(rows), batch_feeds):
            end = min(start + batch_feeds, len(rows))
            batch = collate_history_rows(rows[start:end], table, include_targets=False)
            h_emb = torch.as_tensor(batch["h_emb"], device=dev)
            h_missing = torch.as_tensor(batch["h_missing"], device=dev)
            h_cat = torch.as_tensor(batch["h_category"], device=dev)
            h_type = torch.as_tensor(batch["h_type"], device=dev)
            h_src = torch.as_tensor(batch["h_source"], device=dev)
            lengths = torch.as_tensor(batch["lengths"], device=dev)

            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                seq_vecs, _ = model.encode_last(h_emb, h_missing, h_cat, h_type, h_src, lengths)

            for offset, row_idx in enumerate(range(start, end)):
                c_idx = np.asarray(c_idx_list[row_idx], dtype=np.int32)
                c_cat = np.asarray(c_cats_list[row_idx], dtype=np.int16)
                c_raw, c_ok = gather(table, c_idx)
                n_cand = len(c_idx)
                scores = np.full(n_cand, -2.0, dtype=np.float32)
                if batch["lengths"][offset] > 0 and c_ok.any():
                    c_embs_t = torch.as_tensor(c_raw[c_ok], device=dev)
                    c_cats_t = torch.as_tensor(c_cat[c_ok], device=dev)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                        c_vecs = model.encode_candidates(c_embs_t, c_cats_t).float()
                    dots = (c_vecs @ seq_vecs[offset].float()).cpu().numpy()
                    scores[c_ok] = dots
                all_feeds.append(np.full(n_cand, feed_ids[row_idx], dtype=np.int64))
                all_targets.append(np.asarray(targets_list[row_idx], dtype=np.int8))
                all_scores.append(scores)

    feed = np.concatenate(all_feeds)
    target = np.concatenate(all_targets)
    score = np.concatenate(all_scores)
    return {**ndcg_report(feed, score, target), "large_single": _val_recall30_large_single(feed, score, target)}


def train_sasrec(
    out_dir: Path,
    *,
    max_steps: int = 10_000,
    eval_every: int = 2_000,
    batch_feeds: int = 64,
    max_len: int = 128,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 256,
    dropout: float = 0.1,
    use_cat_head: bool = True,
    use_item_adapter: bool = False,
    until: str = "2026-09-17",
    train_files: int = 0,
    repeat_window: int = 8,
    max_in_batch_neg: int = 2048,
    max_queue_neg: int = 2048,
    queue_capacity: int = 8192,
    hard_cat_frac: float = 0.5,
    cat_loss_weight: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    warmup: int = 500,
    workers: int = 4,
    device: str = "cuda",
    amp: bool = True,
    seed: int = 42,
    eval_val: bool = True,
) -> dict:
    """Train HistorySASRec strictly on train histories `< until` and save best zero-shot checkpoint."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    use_amp = bool(amp) and dev.type == "cuda"

    files = impression_files("train")
    if train_files:
        files = files[:train_files]
    val_files = impression_files("val")

    stream = PreSplitHistoryStream(
        files, batch_feeds=batch_feeds, max_len=max_len, until=until, repeat_window=repeat_window, seed=seed
    )
    eff_workers = min(workers, len(files))
    loader = DataLoader(
        stream,
        batch_size=None,
        num_workers=eff_workers,
        pin_memory=dev.type == "cuda",
        prefetch_factor=4 if eff_workers else None,
        persistent_workers=bool(eff_workers),
        multiprocessing_context="spawn" if eff_workers else None,
    )

    model = HistorySASRec(
        max_len=max_len,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dropout=dropout,
        use_cat_head=use_cat_head,
        use_item_adapter=use_item_adapter,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(step_idx: int) -> float:
        w = max(1, warmup)
        if step_idx < w:
            return (step_idx + 1) / w
        progress = min(1.0, (step_idx - w) / max(1, max_steps - w))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ring_buffer = NegativeRingBuffer(capacity=queue_capacity) if max_queue_neg > 0 else None

    baselines = compute_val_baselines(val_files) if eval_val else {}
    if baselines:
        logger.info(f"sasrec val baselines: {json.dumps(baselines)}")

    best_metric = -np.inf
    best_step = 0
    best_state = None
    history_log = []
    running_losses, running_info, running_cat = [], [], []
    feeds_seen = 0
    started = time.time()

    model.train()
    for step, batch in enumerate(loader, start=1):
        loss, stats = compute_all_position_infonce(
            model,
            batch,
            ring_buffer,
            dev,
            use_amp,
            max_in_batch_neg=max_in_batch_neg,
            max_queue_neg=max_queue_neg,
            hard_cat_frac=hard_cat_frac,
            cat_loss_weight=cat_loss_weight,
            rng=rng,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        feeds_seen += len(batch["lengths"])
        running_losses.append(stats["loss"])
        running_info.append(stats["infonce_loss"])
        running_cat.append(stats["cat_loss"])

        if step % eval_every == 0 or step == max_steps:
            record = {
                "step": step,
                "train_loss": float(np.mean(running_losses)),
                "infonce_loss": float(np.mean(running_info)),
                "cat_loss": float(np.mean(running_cat)),
                "tau": stats["tau"],
                "lr": float(scheduler.get_last_lr()[0]),
                "feeds_seen": feeds_seen,
                "elapsed_sec": round(time.time() - started, 1),
            }
            running_losses, running_info, running_cat = [], [], []
            if eval_val:
                val_metrics = evaluate_val_zeroshot(model, val_files, device=dev, amp=use_amp)
                record["val"] = val_metrics
                score = val_metrics["ndcg"]
                if score > best_metric:
                    best_metric = score
                    best_step = step
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                model.train()
            else:
                best_step = step
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            history_log.append(record)
            logger.info(f"sasrec step {step}: {record}")

        if step >= max_steps:
            break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(best_state, out_dir / "sasrec.pt")
    meta = {
        "model": model.config_dict(),
        "train": {
            "until": until,
            "train_files": len(files),
            "max_steps": max_steps,
            "batch_feeds": batch_feeds,
            "repeat_window": repeat_window,
            "seed": seed,
            "feeds_seen": feeds_seen,
            "elapsed_sec": round(time.time() - started, 1),
        },
        "best_step": best_step,
        "best_val_ndcg": float(best_metric) if eval_val else None,
        "baselines": baselines,
    }
    (out_dir / "sasrec.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out_dir / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history_log))
    return meta
