"""A skill file: plain-text standing instructions for one node, sent as its system message with every request it answers. Works with
any model server, because it is part of the request. It is instructions only: nothing in it is run, and files it mentions are not read."""
from __future__ import annotations

import re
from pathlib import Path

LONG = 6000  # characters (about 1,500 tokens): beyond this a note is printed, because every request carries the whole file
_HEADER = re.compile(r"\A---[ \t]*\n.*?\n---[ \t]*(\n|\Z)", re.S)


def read_skill(path: str | Path) -> str:
    """The file's text without a leading `---` header block (the SKILL.md kind)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"skill file {path}: no such file")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"skill file {path}: not a UTF-8 text file") from None
    text = _HEADER.sub("", text.replace("\r\n", "\n")).strip()
    if not text:
        raise ValueError(f"skill file {path}: it is empty")
    return text
