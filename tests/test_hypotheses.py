from pathlib import Path

from avito_rank.core.frontmatter import read_frontmatter, set_frontmatter
from avito_rank.core.paths import REPO_ROOT
from avito_rank.tracking.hypotheses import Experiment, Hypothesis, problems, render, status_of

README = """---
id: E-1-a
hypothesis: H-001     # from HYPOTHESES.md
status: done             # draft | running | done
decision: null           # accepted | rejected
---

# body
"""


def test_frontmatter_roundtrip_keeps_comments_and_appends_new_keys():
    meta = read_frontmatter(README)
    assert meta == {"id": "E-1-a", "hypothesis": "H-001", "status": "done", "decision": None}
    text = set_frontmatter(README, {"decision": "accepted", "val_ndcg": 0.367812, "delta_ci95": [-0.001, 0.002]})
    assert "decision: accepted" in text and "# accepted | rejected" in text
    meta = read_frontmatter(text)
    assert meta["val_ndcg"] == 0.36781 and meta["delta_ci95"] == [-0.001, 0.002]
    assert text.endswith("# body\n")


def exp(decision=None, status="done", **meta):
    return Experiment("E-x", Path("configs/E-x/README.md"), {"decision": decision, "status": status, **meta})


def test_status_is_derived_from_experiments():
    h = Hypothesis("H-001", "t")
    assert status_of(h, []) == "идея"
    assert status_of(h, [exp(None, "running")]) == "в работе"
    assert status_of(h, [exp("rejected"), exp("accepted")]) == "подтверждена"
    assert status_of(h, [exp("rejected"), exp("rejected")]) == "отклонена"
    assert status_of(h, [exp("rejected"), exp("inconclusive")]) == "неоднозначно"
    assert status_of(h, [exp(None, "failed")]) == "нет результата"
    assert status_of(Hypothesis("H-002", "t", {"Снята": "дубль"}), []) == "снята"


def make_repo(root: Path):
    (root / "HYPOTHESES.md").write_text(
        "# H\n\n<!-- table:start -->\n<!-- table:end -->\n\n## H-001 — Первая\n- Ожидание: +0.01\n- Цена: 1 ч\n"
    )
    for name, ndcg, decision in [("E-1-a", 0.36, "rejected"), ("E-1-b", 0.37, "accepted")]:
        folder = root / "configs" / name
        folder.mkdir(parents=True)
        (folder / "README.md").write_text(
            f"---\nid: {name}\nhypothesis: H-001\nstatus: done\ndecision: {decision}\n"
            f"val_ndcg: {ndcg}\ndelta: 0.01\ndelta_ci95: [0.002, 0.018]\n---\n"
        )
        (folder / "config.py").write_text(f"experiment = dict(id='{name}', hypothesis='H-001')\n")


def test_table_links_experiments_and_bolds_the_best(tmp_path):
    make_repo(tmp_path)
    text = render(tmp_path)
    row = next(line for line in text.splitlines() if line.startswith("| H-001"))
    assert "подтверждена" in row
    assert "[E-1-a](configs/E-1-a/README.md)" in row and "**[E-1-b](configs/E-1-b/README.md)**" in row
    assert "**0.3700**" in row and "+0.0100 [+0.0020, +0.0180]" in row


def test_problems_detect_stale_table_and_unknown_hypothesis(tmp_path):
    make_repo(tmp_path)
    assert problems(tmp_path) == ["HYPOTHESES.md table is outdated: run `uv run python tools/hypotheses.py`"]
    (tmp_path / "HYPOTHESES.md").write_text(render(tmp_path))
    assert problems(tmp_path) == []
    readme = tmp_path / "configs" / "E-1-a" / "README.md"
    readme.write_text(readme.read_text().replace("H-001", "H-099"))
    assert any("H-099 is not in HYPOTHESES.md" in p for p in problems(tmp_path))


def test_repository_hypotheses_are_consistent():
    assert problems(REPO_ROOT) == []
