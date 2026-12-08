"""Pure-stdlib .env loader, project path helpers, and RuntimeConfig factory."""

from __future__ import annotations

import os
from pathlib import Path

from smart_router.contracts import RuntimeConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(env_path: Path | str | None = None) -> dict[str, str]:
    """Load .env key=value entries without overriding variables already set in os.environ."""
    target = Path(env_path) if env_path is not None else PROJECT_ROOT / ".env"
    loaded: dict[str, str] = {}
    if not target.is_file():
        return loaded

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and (
            (value[0] == '"' and value[-1] == '"')
            or (value[0] == "'" and value[-1] == "'")
        ):
            value = value[1:-1]
        if key not in os.environ:
            os.environ[key] = value
            loaded[key] = value

    return loaded


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve relative paths against PROJECT_ROOT while preserving absolute paths."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def load_config(env_path: Path | str | None = None) -> RuntimeConfig:
    """Load optional .env defaults and return a typed RuntimeConfig."""
    load_dotenv(env_path)
    return RuntimeConfig.from_env()
