"""Runtime-owned paths and cache configuration.

The packaged application must not write its database or model cache beside the
source tree.  This module keeps those files under the per-user IssueGate data
directory while retaining environment overrides for servers and tests.
"""

from __future__ import annotations

import os
from pathlib import Path


APP_DIR_NAME = "IssueGate"


def data_dir() -> Path:
    """Return the writable per-user runtime directory.

    ``ISSUEGATE_DATA_DIR`` is an explicit override used by deployments and
    tests.  Windows uses ``%LOCALAPPDATA%``; other platforms use the standard
    XDG data location so development remains portable.
    """

    override = os.getenv("ISSUEGATE_DATA_DIR")
    if override and override.strip():
        root = Path(override).expanduser()
    elif os.name == "nt":
        root = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / APP_DIR_NAME
    else:
        root = Path(os.getenv("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / APP_DIR_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def database_path() -> Path:
    """Return the SQLite path, honoring the server/test override."""

    configured = os.getenv("ISSUEGATE_DB_PATH")
    path = Path(configured).expanduser() if configured and configured.strip() else data_dir() / "issuegate.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    path = data_dir() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_dir() -> Path:
    path = data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_model_cache() -> Path:
    """Point common ML caches at the IssueGate runtime directory.

    Existing administrator-provided values win.  The function is intentionally
    lazy and is called immediately before importing sentence-transformers.
    """

    root = model_dir()
    huggingface = root / "huggingface"
    sentence_transformers = root / "sentence-transformers"
    torch = root / "torch"
    for path in (huggingface, sentence_transformers, torch):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(huggingface))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(huggingface / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(huggingface / "transformers"))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(sentence_transformers))
    os.environ.setdefault("TORCH_HOME", str(torch))
    return root

