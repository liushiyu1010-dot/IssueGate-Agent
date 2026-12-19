"""Load IssueGate credentials from the local secrets file (outside the repo).

Resolution order per credential: an already-set process environment variable
wins; otherwise the fixed local file ``%USERPROFILE%\\.issuegate\\secrets.env``
is read as a fallback. Values are returned only to in-process callers, which
must keep them in environment scope — never log, echo, or write them into the
repository, artifacts, or any JSON/README/doc.

The canonical secrets file lives OUTSIDE the repository on purpose; nothing in
this module ever writes it.
"""

from __future__ import annotations

import os
from pathlib import Path

SECRETS_FILE = Path.home() / ".issuegate" / "secrets.env"


def _load() -> dict[str, str]:
    if not SECRETS_FILE.exists():
        return {}
    values: dict[str, str] = {}
    for line in SECRETS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key:
            values[key] = value.strip()
    return values


def github_token() -> str | None:
    """GITHUB_TOKEN from the process env, else the local secrets file."""
    environment_key = os.getenv("GITHUB_TOKEN")
    if environment_key:
        return environment_key
    # Public deployments must never inherit a developer's local fallback file.
    # Render supplies this value through its managed environment instead.
    if os.getenv("ISSUEGATE_ENV", "development").strip().lower() == "production":
        return None
    return _load().get("GITHUB_TOKEN") or None


def deepseek_api_key() -> str | None:
    """Return an environment key or its optional local-file fallback."""
    environment_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if environment_key:
        return environment_key
    if os.getenv("ISSUEGATE_DISABLE_DEEPSEEK_SECRET_FILE") == "1":
        return None
    values = _load()
    return values.get("DEEPSEEK_API_KEY") or values.get("OPENAI_API_KEY") or None
