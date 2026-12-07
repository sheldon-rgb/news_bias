"""Tiny .env reader so API keys live in a text file next to app.py instead of being typed into the website.
(No extra package needed.) Real environment variables always win over the file."""
from __future__ import annotations

import os
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env(path: str | Path | None = None) -> bool:
    p = Path(path) if path else ENV_PATH
    if not p.is_file():
        return False
    for line in p.read_text(encoding="utf-8-sig").splitlines():  # utf-8-sig: Notepad may add an invisible BOM
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key):
            os.environ[key] = value
    return True
