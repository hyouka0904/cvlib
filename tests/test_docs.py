"""The command lines in the documentation exist."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cvlib.tui.commands as tui
from cvlib.cli.main import build_parser

ROOT = Path(__file__).parents[1]
FILES = [*ROOT.glob("docs/**/*.md"), *ROOT.glob("README*.md")]


def commands(p: argparse.ArgumentParser, path: tuple[str, ...] = ()):
    yield path, {o for a in p._actions for o in a.option_strings}
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            for name, q in a.choices.items():
                yield from commands(q, (*path, name))


def test_commands_and_options_in_code_blocks():
    known, wrong, seen = dict(commands(build_parser())), [], 0
    for f in FILES:
        text = re.sub(r"\\\n\s*", " ", f.read_text(encoding="utf-8"))
        for block in re.findall(r"```bash\n(.*?)```", text, re.S):
            for line in re.findall(r"^cvlib +([^\n#]+)", block, re.M):
                line = re.split(r"&&|\||\s-- ", line)[0]
                words, path = line.split(), ()
                while words and (*path, words[0]) in known:
                    path = (*path, words.pop(0))
                seen += 1
                bad = [o for o in re.findall(r"(?<!\S)--[a-z][\w-]*", line) if o not in known[path]]
                if (words and not path) or bad:
                    wrong.append((f.name, line, bad))
    assert seen > 100 and not wrong


def test_every_command_of_the_terminal_interface_is_described():
    text = (ROOT / "docs/features/terminal-interface.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`/([a-z]+)\b", text))
    assert named == set(tui.COMMANDS)
