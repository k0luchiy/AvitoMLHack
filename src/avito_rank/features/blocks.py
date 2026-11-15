"""Feature blocks computed per feed. Column names are part of the cache contract:
renaming a column requires a new feature version."""
import numpy as np

from ..core.paths import work_dir
from ..core.registry import FEATURES
from .base import DECAY, EPS, FeatureBlock, FeedContext

EVENT_TYPES = tuple(range(1, 11))
EVENT_SOURCES = (0, 1, 2, 3, 4, 5)


@FEATURES.register("user_item")
class UserItem(FeatureBlock):
    """Similarity of the candidate to the user embedding."""

    def compute(self, ctx: FeedContext):
        dot = ctx.cand @ ctx.user
        cos = dot / (np.maximum(ctx.cand_norm, EPS) * max(ctx.user_norm, EPS))
        return {
            "dot": dot, "cos": cos, "item_norm": ctx.cand_norm,
            "user_norm": np.full(ctx.m, ctx.user_norm, np.float32),
            "emb_missing": (~ctx.cand_present).astype(np.float32),
        }


@FEATURES.register("candidate_set")
class CandidateSet(FeatureBlock):
    """How typical the candidate is among the other candidates of the feed."""

    def compute(self, ctx: FeedContext):
        if ctx.m < 2:
            return {"cc_mean": ctx.zeros(), "cc_max": ctx.zeros(), "cos_feed_centroid": ctx.zeros()}
        cc = ctx.cand_unit @ ctx.cand_unit.T
        np.fill_diagonal(cc, np.nan)
        centroid = ctx.cand_unit.mean(0)
        centroid /= max(np.linalg.norm(centroid), EPS)
        return {"cc_mean": np.nanmean(cc, 1), "cc_max": np.nanmax(cc, 1), "cos_feed_centroid": ctx.cand_unit @ centroid}


@FEATURES.register("history_similarity")
class HistorySimilarity(FeatureBlock):
    """Candidate vs history embeddings: max/mean/top-k/recency-weighted, per event type and source.
    History has no timestamps, only order (index 0 = newest), so recency = index."""

    NAMES = ["h_max", "h_max8", "h_max32", "h_mean", "h_top5", "h_wmean", "h_argmax_pos", "h_argmax_type",
             "h_argmax_src", "h_n08", "h_n09", "h_n06", "h_centroid", "h_centroid16"]

    def compute(self, ctx: FeedContext):
        out = {"hist_len": np.full(ctx.m, ctx.h, np.float32)}
        if ctx.h == 0:
            out.update({name: ctx.nan() for name in self.NAMES})
            for t in EVENT_TYPES:
                out[f"h_max_t{t}"] = ctx.nan()
                out[f"h_cnt_t{t}"] = ctx.zeros()
            for s in EVENT_SOURCES:
                out[f"h_max_s{s}"] = ctx.nan()
            return out
        s, ok = ctx.sim, ctx.hist_present
        valid = int(ok.sum())
        masked = np.where(ok[None, :], s, np.nan)
        out["h_max"] = s.max(1) if valid else ctx.nan()
        out["h_max8"] = s[:, :8].max(1) if ok[:8].any() else ctx.nan()
        out["h_max32"] = s[:, :32].max(1) if ok[:32].any() else ctx.nan()
        out["h_mean"] = np.nanmean(masked, 1) if valid else ctx.nan()
        out["h_top5"] = -np.partition(-s, 4, axis=1)[:, :5].mean(1) if valid >= 5 else ctx.nan()
        weights = DECAY[: ctx.h] * ok
        out["h_wmean"] = (np.nan_to_num(masked) * weights).sum(1) / max(weights.sum(), EPS)
        best = s.argmax(1)
        out["h_argmax_pos"] = best.astype(np.float32)
        out["h_argmax_type"] = ctx.event_type[best].astype(np.float32)
        out["h_argmax_src"] = ctx.event_source[best].astype(np.float32)
        out["h_n08"] = (s > 0.8).sum(1).astype(np.float32)
        out["h_n09"] = (s > 0.9).sum(1).astype(np.float32)
        out["h_n06"] = (s > 0.6).sum(1).astype(np.float32)
        out["h_centroid"] = self._centroid_cos(ctx, ok)
        recent = ok.copy()
        recent[16:] = False
        out["h_centroid16"] = self._centroid_cos(ctx, recent)
        for t in EVENT_TYPES:
            mask = (ctx.event_type == t) & ok
            out[f"h_max_t{t}"] = s[:, mask].max(1) if mask.any() else ctx.nan()
            out[f"h_cnt_t{t}"] = np.full(ctx.m, (ctx.event_type == t).sum(), np.float32)
        for src in EVENT_SOURCES:
            mask = (ctx.event_source == src) & ok
            out[f"h_max_s{src}"] = s[:, mask].max(1) if mask.any() else ctx.nan()
        return out

    @staticmethod
    def _centroid_cos(ctx: FeedContext, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return ctx.nan()
        centroid = ctx.hist_unit[mask].mean(0)
        return ctx.cand_unit @ (centroid / max(np.linalg.norm(centroid), EPS))


@FEATURES.register("history_category")
class HistoryCategory(FeatureBlock):
    """Candidate category vs history categories (counts, share, recency, per event type)."""

    def compute(self, ctx: FeedContext):
        if ctx.h == 0:
            out = {k: ctx.zeros() for k in ["cat_cnt", "cat_frac", "cat_cnt16", "cat_wcnt"]}
            out["cat_first"] = np.full(ctx.m, 300, np.float32)
            out.update({f"cat_cnt_t{t}": ctx.zeros() for t in EVENT_TYPES})
            out["h_max_samecat"] = ctx.nan()
            return out
        eq = ctx.same_category
        count = eq.sum(1)
        out = {
            "cat_cnt": count.astype(np.float32),
            "cat_frac": count / ctx.h,
            "cat_cnt16": eq[:, :16].sum(1).astype(np.float32),
            "cat_wcnt": (eq * DECAY[: ctx.h]).sum(1),
            "cat_first": np.where(count > 0, eq.argmax(1), 300).astype(np.float32),
        }
        for t in EVENT_TYPES:
            out[f"cat_cnt_t{t}"] = (eq & (ctx.event_type == t)[None, :]).sum(1).astype(np.float32)
        same = np.where(eq & ctx.hist_present[None, :], ctx.sim, -2.0)
        out["h_max_samecat"] = np.where(count > 0, same.max(1), np.nan)
        return out


@FEATURES.register("history_source_recent")
class HistorySourceRecent(FeatureBlock):
    """H-014: short-term interest inside one strong history source (source 1, by gain of h_max_s1).

    The history is first restricted to the source, then its first K events are taken (index 0 =
    newest); cosine aggregates use only events with a valid embedding. Feed-level counts of the
    source in the overall prefixes 16/64 and the overall index of its newest event tell a recent
    profile from a long inactive one. Windows are fixed in HYPOTHESES.md (H-014), not tuned."""

    SOURCE = 1
    WINDOWS = (4, 16)
    PREFIXES = (16, 64)
    NONE = 300.0  # newest-event index when the source is absent (history is at most 256 long)

    def compute(self, ctx: FeedContext):
        s = self.SOURCE
        out = {}
        source = ctx.event_source == s if ctx.h else np.zeros(0, bool)
        valid = np.flatnonzero(source & ctx.hist_present) if ctx.h else np.zeros(0, int)
        for k in self.WINDOWS:
            idx = valid[:k]
            if len(idx):
                sim = ctx.sim[:, idx]
                out[f"s{s}_max{k}"], out[f"s{s}_mean{k}"] = sim.max(1), sim.mean(1)
            else:
                out[f"s{s}_max{k}"], out[f"s{s}_mean{k}"] = ctx.nan(), ctx.nan()
        idx = valid[:16]
        if len(idx):
            centroid = ctx.hist_unit[idx].mean(0)
            out[f"s{s}_cent16"] = ctx.cand_unit @ (centroid / max(np.linalg.norm(centroid), EPS))
        else:
            out[f"s{s}_cent16"] = ctx.nan()
        for p in self.PREFIXES:
            out[f"s{s}_cnt{p}"] = np.full(ctx.m, source[:p].sum(), np.float32)
        newest = np.flatnonzero(source)
        out[f"s{s}_last_pos"] = np.full(ctx.m, newest[0] if len(newest) else self.NONE, np.float32)
        return out


@FEATURES.register("history_unique")
class HistoryUnique(FeatureBlock):
    """H-013: candidate vs the history's *unique* items, so a repeatedly touched item counts once.

    An item is represented by its newest occurrence (index 0 = newest); item_id 0 (unknown) is
    never merged, each such event stays separate. Similarity aggregates use only items with a
    valid embedding. Repeats are kept as a separate signal: how often the closest item occurs."""

    def compute(self, ctx: FeedContext):
        names = ["u_mean", "u_top5", "u_centroid", "u_share08", "u_share06", "u_argmax_pos", "u_argmax_reps"]
        if ctx.h == 0:
            out = {name: ctx.nan() for name in names}
            out["u_n"] = ctx.zeros()
            return out
        items = np.asarray(ctx.row["history__item_id"], np.int64)
        keyed = np.where(items > 0, items, -1 - np.arange(ctx.h))  # unknown ids stay distinct
        _, first, counts = np.unique(keyed, return_index=True, return_counts=True)
        unique = first[ctx.hist_present[first]]  # newest occurrence of each item with an embedding
        reps = counts[ctx.hist_present[first]]
        out = {"u_n": np.full(ctx.m, len(unique), np.float32)}
        if not len(unique):
            out.update({name: ctx.nan() for name in names})
            return out
        s = ctx.sim[:, unique]
        k = min(5, len(unique))
        out["u_mean"] = s.mean(1)
        out["u_top5"] = -np.partition(-s, k - 1, axis=1)[:, :k].mean(1)
        centroid = ctx.hist_unit[unique].mean(0)
        out["u_centroid"] = ctx.cand_unit @ (centroid / max(np.linalg.norm(centroid), EPS))
        out["u_share08"] = (s > 0.8).mean(1)
        out["u_share06"] = (s > 0.6).mean(1)
        best = s.argmax(1)
        out["u_argmax_pos"] = unique[best].astype(np.float32)
        out["u_argmax_reps"] = reps[best].astype(np.float32)
        return out


@FEATURES.register("embedding_pca")
class EmbeddingPCA(FeatureBlock):
    def __init__(self):
        path = work_dir() / "features" / "embedding_pca_v1.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run tools/fit_embedding_pca.py first")
        data = np.load(path)
        self.components = data["components"].astype(np.float32)
        self.mean = data["mean"].astype(np.float32)

    def compute(self, ctx: FeedContext):
        candidates = (ctx.cand_unit - self.mean) @ self.components.T
        user = ctx.user / max(ctx.user_norm, EPS)
        user = (user - self.mean) @ self.components.T
        return {
            f"pca_prod_{index:02d}": candidates[:, index] * user[index]
            for index in range(len(self.components))
        }
