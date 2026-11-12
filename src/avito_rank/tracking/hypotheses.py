"""Hypothesis registry: HYPOTHESES.md at the repository root.

People write one section per hypothesis (append new ones at the end):

    ## H-003 — Item statistics from train
    - Почему: ...
    - Ожидание: ...
    - Цена: ...
    - Снята: <reason>            (optional: the hypothesis is dropped without testing)

The table between <!-- table:start --> and <!-- table:end --> is generated: status,
links to experiments and their numbers come from configs/E-*/README.md frontmatter
(`hypothesis`, `status`, `decision`, `val_ndcg`, `delta`, `delta_ci95`, `baseline`),
which tools/train.py fills in. Never edit the table by hand: run tools/hypotheses.py.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..core.config import load_config
from ..core.frontmatter import read_frontmatter

START, END = "<!-- table:start -->", "<!-- table:end -->"
_SECTION = re.compile(r"^## (?P<id>H-\d{3})\s*[—–-]\s*(?P<title>.+?)\s*$")
_FIELD = re.compile(r"^-\s*(?P<key>Почему|Ожидание|Цена|Снята):\s*(?P<value>.+?)\s*$")
_ID = re.compile(r"^H-\d{3}$")


@dataclass
class Hypothesis:
    id: str
    title: str
    fields: dict = field(default_factory=dict)


@dataclass
class Experiment:
    id: str
    readme: Path
    meta: dict


def parse_hypotheses(text: str) -> list[Hypothesis]:
    items: list[Hypothesis] = []
    for line in text.splitlines():
        if match := _SECTION.match(line):
            items.append(Hypothesis(match["id"], match["title"]))
        elif items and (match := _FIELD.match(line)):
            items[-1].fields[match["key"]] = match["value"]
    return items


def load_experiments(configs_dir: Path) -> list[Experiment]:
    out = []
    for readme in sorted(configs_dir.glob("E-*/README.md")):
        out.append(Experiment(readme.parent.name, readme, read_frontmatter(readme.read_text())))
    return out


def status_of(hypothesis: Hypothesis, experiments: list[Experiment]) -> str:
    if "Снята" in hypothesis.fields:
        return "снята"
    if not experiments:
        return "идея"
    decisions = [e.meta.get("decision") for e in experiments]
    if "accepted" in decisions:
        return "подтверждена"
    if any(d is None and e.meta.get("status") not in ("failed", "abandoned") for d, e in zip(decisions, experiments)):
        return "в работе"
    decided = [d for d in decisions if d]
    if decided and all(d == "rejected" for d in decided):
        return "отклонена"
    if decided:
        return "неоднозначно"
    return "нет результата"


def _num(value, signed=False) -> str:
    if value is None:
        return "—"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def render_table(hypotheses: list[Hypothesis], experiments: list[Experiment], root: Path) -> str:
    by_hyp: dict[str, list[Experiment]] = {}
    for e in experiments:
        by_hyp.setdefault(e.meta.get("hypothesis"), []).append(e)
    lines = [
        "| ID | Гипотеза | Ожидание | Цена | Статус | Эксперименты | val NDCG | Δ к baseline (95% CI) |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for h in hypotheses:
        exps = by_hyp.get(h.id, [])
        scored = [e for e in exps if e.meta.get("val_ndcg") is not None]
        best = max(scored, key=lambda e: e.meta["val_ndcg"]) if scored else None
        links, ndcgs, deltas = [], [], []
        for e in exps:
            link = f"[{e.id}]({e.readme.relative_to(root).as_posix()})"
            mark = "**" if e is best and len(scored) > 1 else ""
            links.append(f"{mark}{link}{mark}")
            ndcgs.append(f"{mark}{_num(e.meta.get('val_ndcg'))}{mark}")
            ci = e.meta.get("delta_ci95")
            delta = _num(e.meta.get("delta"), signed=True)
            if ci and e.meta.get("delta") is not None:
                delta += f" [{ci[0]:+.4f}, {ci[1]:+.4f}]"
            deltas.append(delta)
        lines.append(
            f"| {h.id} | {h.title} | {h.fields.get('Ожидание', '')} | {h.fields.get('Цена', '')} | "
            f"{status_of(h, exps)} | {'<br>'.join(links) or '—'} | {'<br>'.join(ndcgs) or ''} | {'<br>'.join(deltas) or ''} |"
        )
    return "\n".join(lines)


def problems(root: Path) -> list[str]:
    """Consistency problems between HYPOTHESES.md and configs/E-*/ (empty list = all good)."""
    path = root / "HYPOTHESES.md"
    if not path.exists():
        return [f"{path} is missing"]
    text = path.read_text()
    hypotheses = parse_hypotheses(text)
    found = []
    ids = [h.id for h in hypotheses]
    found += [f"duplicate hypothesis id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    if START not in text or END not in text:
        found.append("HYPOTHESES.md has no generated table markers")
    for e in load_experiments(root / "configs"):
        hyp = e.meta.get("hypothesis")
        if not hyp or not _ID.match(str(hyp)):
            found.append(f"{e.id}: README frontmatter needs `hypothesis: H-NNN`")
        elif hyp not in ids:
            found.append(f"{e.id}: hypothesis {hyp} is not in HYPOTHESES.md")
        if e.meta.get("id") != e.id:
            found.append(f"{e.id}: README id is {e.meta.get('id')!r}")
        config = e.readme.parent / "config.py"
        if config.exists():
            exp_cfg = load_config(config).experiment
            if exp_cfg.get("id") != e.id:
                found.append(f"{e.id}: config experiment.id is {exp_cfg.get('id')!r}")
            if exp_cfg.get("hypothesis") != hyp:
                found.append(f"{e.id}: config experiment.hypothesis {exp_cfg.get('hypothesis')!r} != README {hyp!r}")
    if not found and render(root) != text:
        found.append("HYPOTHESES.md table is outdated: run `uv run python tools/hypotheses.py`")
    return found


def render(root: Path) -> str:
    """Full HYPOTHESES.md text with a freshly generated table."""
    text = (root / "HYPOTHESES.md").read_text()
    table = render_table(parse_hypotheses(text), load_experiments(root / "configs"), root)
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{table}\n{END}{tail}"


def update(root: Path) -> bool:
    """Regenerate the table in place; returns True if the file changed."""
    path = root / "HYPOTHESES.md"
    if not path.exists():
        return False
    new = render(root)
    changed = new != path.read_text()
    if changed:
        path.write_text(new)
    return changed
