"""Minimal frontmatter for experiment READMEs: flat `key: value  # comment` lines between
the first two `---`. Values: null, numbers, strings, JSON lists. Updating keeps comments
and the order of existing keys; new keys are appended before the closing `---`."""
import json
import re

_LINE = re.compile(r"^(?P<key>[A-Za-z_][\w]*):(?P<value>[^#]*?)\s*(?P<comment>#.*)?$")


def _split(text: str) -> tuple[list[str], list[str], list[str]]:
    lines = text.splitlines(keepends=False)
    if not lines or lines[0].strip() != "---":
        raise ValueError("README has no frontmatter (must start with '---')")
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise ValueError("Frontmatter is not closed with '---'")
    return lines[:1], lines[1:end], lines[end:]


def _parse(raw: str):
    raw = raw.strip()
    if raw in ("", "null", "~"):
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip("'\"")


def _format(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.5f}"
    if isinstance(value, (list, tuple)):
        return json.dumps([round(v, 5) if isinstance(v, float) else v for v in value])
    return str(value)


def read_frontmatter(text: str) -> dict:
    _, body, _ = _split(text)
    out = {}
    for line in body:
        match = _LINE.match(line)
        if match:
            out[match["key"]] = _parse(match["value"])
    return out


def set_frontmatter(text: str, updates: dict) -> str:
    head, body, tail = _split(text)
    remaining = dict(updates)
    for i, line in enumerate(body):
        match = _LINE.match(line)
        if match and match["key"] in remaining:
            key = match["key"]
            new = f"{key}: {_format(remaining.pop(key))}"
            if match["comment"]:
                new = f"{new:<24} {match['comment']}"
            body[i] = new
    body += [f"{key}: {_format(value)}" for key, value in remaining.items()]
    trailing = "\n" if text.endswith("\n") else ""
    return "\n".join(head + body + tail) + trailing
