from __future__ import annotations

import re

from pydantic import BaseModel, Field


class TechnicalClues(BaseModel):
    paths: list[str] = Field(default_factory=list)
    symbols: list[str] = Field(default_factory=list)
    exceptions: list[str] = Field(default_factory=list)
    commands: list[str] = Field(default_factory=list)
    benchmarks: list[str] = Field(default_factory=list)
    versions: list[str] = Field(default_factory=list)
    platforms: list[str] = Field(default_factory=list)
    reproduction_steps: list[str] = Field(default_factory=list)
    proposed_fixes: list[str] = Field(default_factory=list)
    proposal_points: list[str] = Field(default_factory=list)
    missing_bug_fields: list[str] = Field(default_factory=list)


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))


def extract_clues(title: str, body: str, category: str | None = None) -> TechnicalClues:
    text = f"{title}\n{body}"
    paths = _unique(re.findall(r"(?<![\w./-])([\w.-]+(?:/[\w.-]+)+\.(?:py|js|ts|tsx|jsx|go|rs|java|kt|cpp|c|h|md|mdx|toml|yaml|yml|json))(?:[:#]L?\d+)?", text))
    paths = [path for path in paths if not path.lower().startswith(("test/", "tests/"))]
    symbols = _unique(re.findall(r"\b(?:self\.|this\.)[A-Za-z_]\w*|`([A-Za-z_]\w*)`", text))
    symbols = _unique([item if isinstance(item, str) else item[0] for item in symbols] + re.findall(r"\b(?:self|this)\.([A-Za-z_]\w*)", text))
    dotted = re.findall(r"\b(?:self|this)\.([A-Za-z_]\w*)", text)
    symbols = _unique([f"self.{item}" if f"self.{item}" in text else item for item in dotted] + symbols)
    exceptions = _unique(re.findall(r"\b[A-Z][A-Za-z]+(?:Error|Exception)\b", text))
    commands = _unique(re.findall(r"(?:^|[;\n])\s*(?:run\s+)?((?:pytest|python|pip|npm|pnpm|yarn|cargo|go test)\b[^\n;]*)", text, re.IGNORECASE))
    benchmarks = _unique(re.findall(r"[^\n;]*(?:benchmark|\bO\([^)]*\)|\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds?|x faster|ops/s))[^\n;]*", text, re.IGNORECASE))
    versions = _unique(re.findall(r"(?:version|版本|\bv)\s*[:=]?\s*(v?\d+(?:\.\d+)+)", text, re.IGNORECASE))
    platforms = _unique(re.findall(r"\b(?:Windows|Linux|macOS|Ubuntu|Docker|Kubernetes)\b", text, re.IGNORECASE))
    reproduction = _unique(re.findall(r"^\s*\d+[.)]\s*(.+)$", body, re.MULTILINE))
    proposed = _unique(re.findall(r"(?:fix|solution|建议修改|修复建议)\s*[:：]\s*([^\n]+)", body, re.IGNORECASE))
    proposal_points = _unique(re.findall(r"(?:add|support|provide|增加|支持|提供)\s+([^\n.。]+)", text, re.IGNORECASE))
    missing: list[str] = []
    if category == "bug":
        if not versions:
            missing.append("版本")
        if not reproduction and not commands:
            missing.append("复现或验证路径")
        if not exceptions and not re.search(r"error|actual|实际|报错|失败", text, re.IGNORECASE):
            missing.append("实际行为或报错")
    return TechnicalClues(paths=paths, symbols=symbols, exceptions=exceptions, commands=commands, benchmarks=benchmarks, versions=versions, platforms=platforms, reproduction_steps=reproduction, proposed_fixes=proposed, proposal_points=proposal_points, missing_bug_fields=missing)


def merge_clues(rules: TechnicalClues, model: TechnicalClues) -> TechnicalClues:
    return TechnicalClues(**{
        name: _unique([*getattr(rules, name), *getattr(model, name)])
        for name in TechnicalClues.model_fields
    })
