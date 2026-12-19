from __future__ import annotations

import json
from importlib.resources import files
from typing import Any


def _text(name: str) -> str:
    return files(__package__).joinpath(name).read_text(encoding="utf-8")


def load_demo_payload() -> dict[str, Any]:
    return json.loads(_text("demo_repository.json"))


def load_evaluation_cases() -> list[dict[str, Any]]:
    return [json.loads(line) for line in _text("eval_cases.jsonl").splitlines() if line.strip()]
