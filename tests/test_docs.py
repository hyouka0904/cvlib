"""The documentation: its command lines exist, its links lead somewhere, and both languages say the same."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

import cvlib.tui.commands as tui
from cvlib.cli.main import build_parser

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
EN, ZH = DOCS / "en", DOCS / "zh-TW"
FILES = [*ROOT.glob("docs/**/*.md"), *ROOT.glob("README*.md")]
NAMES = sorted(p.relative_to(EN).as_posix() for p in EN.rglob("*.md"))
SKILL = ROOT / ".claude/skills/verify-cvlib"
MAP = sorted(p for p in (SKILL / "features").glob("*.md") if p.name != "README.md")
AGENT = [ROOT / "HANDOFF.md", ROOT / "AGENTS.md", ROOT / "CLAUDE.md", *SKILL.rglob("*.md")]
BLOCK = re.compile(r"^ *```(\w*)[^\n]*\n(.*?)^ *```", re.S | re.M)


def commands(p: argparse.ArgumentParser, path: tuple[str, ...] = ()):
    yield path, {o for a in p._actions for o in a.option_strings}
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            for name, q in a.choices.items():
                yield from commands(q, (*path, name))


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def headings(text: str) -> list[tuple[int, str]]:
    """Level and GitHub anchor of every heading."""
    out, seen = [], {}
    for marks, title in re.findall(r"^(#{1,6}) +(.+)$", BLOCK.sub("", text), re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title).strip().lower()
        slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
        n = seen[slug] = seen.get(slug, -1) + 1
        out.append((len(marks), f"{slug}-{n}" if n else slug))
    return out


def links(text: str) -> list[str]:
    found = re.findall(r"\]\(([^)\s]+)\)", re.sub(r"`[^`\n]*`", "", BLOCK.sub("", text)))
    return [t for t in found if not re.match(r"[a-z]+:", t)]


def code(text: str) -> list[tuple[str, list[str] | None]]:
    """Every code block without its comments; what drawings and plain text say differs between the languages."""
    def lines(b: str) -> list[str]:
        return [re.sub(r"\s*#.*", "", x).rstrip() for x in b.splitlines()]

    return [(kind, None if kind in ("text", "mermaid", "") else lines(b)) for kind, b in BLOCK.findall(text)]


def test_commands_and_options_in_code_blocks():
    known, wrong, seen = dict(commands(build_parser())), [], 0
    for f in FILES:
        text = re.sub(r"\\\n\s*", " ", read(f))
        for block in re.findall(r"```bash\n(.*?)```", text, re.S):
            for line in re.findall(r"^cvlib +([^\n#]+)", block, re.M):
                line = re.split(r"&&|\||\s-- ", line)[0]
                words, path = line.split(), ()
                while words and (*path, words[0]) in known:
                    path = (*path, words.pop(0))
                seen += 1
                bad = [o for o in re.findall(r"(?<!\S)--[a-z][\w-]*", line) if o not in known[path]]
                if (words and not path) or bad:
                    wrong.append((f.relative_to(ROOT).as_posix(), line, bad))
    assert seen > 200 and not wrong


@pytest.mark.parametrize("folder", [EN, ZH], ids=lambda p: p.name)
def test_every_command_of_the_terminal_interface_is_described(folder):
    named = set(re.findall(r"`/([a-z]+)\b", read(folder / "features/terminal-interface.md")))
    assert named == set(tui.COMMANDS)


def test_links_lead_to_files_and_headings():
    wrong = []
    for f in [*FILES, *AGENT, *ROOT.glob("benchmarks/**/*.md")]:
        for target in links(read(f)):
            path, _, anchor = target.partition("#")
            p = Path(os.path.normpath(f.parent / path)) if path else f
            if not p.exists() or (anchor and unquote(anchor) not in [a for _, a in headings(read(p))]):
                wrong.append((f.relative_to(ROOT).as_posix(), target))
    assert not wrong


def test_named_test_files_exist():
    named = {(t, f.relative_to(ROOT).as_posix()) for f in [*FILES, *AGENT]
             for t in re.findall(r"\btest_\w+\.py", read(f))}
    assert named and not [(t, f) for t, f in sorted(named) if not (ROOT / "tests" / t).exists()]


def test_every_document_is_in_the_index():
    listed = {t.partition("#")[0] for t in links(read(EN / "DEVELOPMENT.md"))}
    missing = [n for n in NAMES if n != "DEVELOPMENT.md" and n not in listed]
    assert not missing, "link these in DEVELOPMENT.md of both languages"


def test_handoff_stays_short():
    assert len(read(ROOT / "HANDOFF.md").splitlines()) <= 150, "remove what is merged or outdated"


@pytest.mark.parametrize("file", MAP, ids=lambda p: p.stem)
def test_verification_map_keeps_its_sections(file):
    assert re.findall(r"^## (.+)$", BLOCK.sub("", read(file)), re.M) == [
        "Sub-features", "How to get to it (user POV)", "Driving it with control.py", "Gotchas"]


def test_every_feature_of_the_map_is_replayed():
    flow = read(ROOT / ".github/workflows/verify-map.yml")
    replayed = [n for names in re.findall(r"features: ([^}]+)}", flow) for n in names.split()]
    assert sorted(replayed) == [p.stem for p in MAP], "features/*.md and the matrix of verify-map.yml differ"


def test_both_languages_have_the_same_documents():
    assert NAMES and NAMES == sorted(p.relative_to(ZH).as_posix() for p in ZH.rglob("*.md"))
    # docs/agents holds settings that skills read, in English only
    assert not [p for p in DOCS.rglob("*.md") if not {EN, ZH, DOCS / "agents"} & {*p.parents}]


@pytest.mark.parametrize("name", NAMES)
def test_both_languages_have_the_same_parts(name):
    """A heading, table row, link or command that was changed in one language only."""
    en, zh = read(EN / name), read(ZH / name)
    assert [n for n, _ in headings(en)] == [n for n, _ in headings(zh)]
    assert code(en) == code(zh)
    plain = [BLOCK.sub("", t) for t in (en, zh)]
    assert len(re.findall(r"^ *\|", plain[0], re.M)) == len(re.findall(r"^ *\|", plain[1], re.M))
    at = [[a for _, a in headings(t)] for t in (en, zh)]

    def ends(text: str, side: int, folder: Path) -> list[tuple[str, int]]:
        """Files the document links to; an anchor counts by the position of its heading."""
        out = []
        for target in links(text):
            path, _, anchor = target.partition("#")
            p = Path(os.path.normpath((folder / name).parent / path)) if path else folder / name
            inside = folder in p.parents
            place = -1
            if anchor and inside:
                place = (at[side] if not path else [a for _, a in headings(read(p))]).index(unquote(anchor))
            shown = p.relative_to(folder) if inside else p.relative_to(ROOT)
            out.append((shown.as_posix().replace("README.zh-TW.md", "README.md"), place))
        return sorted(out)

    assert ends(en, 0, EN) == ends(zh, 1, ZH)
