"""Read `.env` into the process environment.

Kept deliberately small: no dependency, no logging, and it never prints a
value.  `.env` is in `.gitignore` and must stay there.

The file may spell the credential either way round.  `ANTHROPIC_API_KEY` is
what the proposer reads; a bare `API_KEY` is accepted as an alias, because
that is what the project's own `.env` uses.  A variable already set in the
environment always wins, so `ANTHROPIC_API_KEY=... python script.py` still
overrides the file.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: str | Path | None = None) -> list[str]:
    """Set variables from `.env`; return the names loaded, never the values."""
    p = Path(path) if path else ROOT / ".env"
    if not p.is_file():
        return []

    loaded: list[str] = []
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        name, _, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not name:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name not in os.environ:
            os.environ[name] = value
            loaded.append(name)

    # The proposer reads ANTHROPIC_API_KEY; accept API_KEY as the alias.
    if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = os.environ["API_KEY"]
        loaded.append("ANTHROPIC_API_KEY (from API_KEY)")
    return loaded


def anthropic_key_problem() -> str | None:
    """Why the credential in the environment will not work, or None.

    Cheap shape checks only, so a wrong-provider key fails here instead of as
    an HTTP 401 three minutes into a paid run.  Never returns the value.
    """
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        return ("No API key. Put ANTHROPIC_API_KEY (or API_KEY) in .env, or export it.")
    if key.startswith(("sk-proj-", "sk-svcacct-")):
        return (
            "The key in .env is an OpenAI key (it starts with 'sk-proj-'), and this "
            "runner calls api.anthropic.com, which will reject it with a 401. Either "
            "put an Anthropic key (sk-ant-...) in .env, or run a proposer written "
            "against the OpenAI API."
        )
    if not key.startswith("sk-ant-"):
        return (
            "The key in .env does not look like an Anthropic key (those start with "
            "'sk-ant-'). If it is a proxy credential, set ANTHROPIC_BASE_URL too."
        )
    return None
