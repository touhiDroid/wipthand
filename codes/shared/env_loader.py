"""Load KEY=VALUE pairs from a .env file without external deps."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def find_dotenv(start: Optional[Path] = None) -> Optional[Path]:
    """Walk parents from ``start`` (or this file) looking for ``.env``."""
    here = (start or Path(__file__).resolve()).resolve()
    if here.is_file():
        here = here.parent
    # Prefer project root (…/wipthand/.env) then codes/.env
    candidates = [
        here / ".env",
        here.parent / ".env" if here.name == "shared" else None,
        here.parents[1] / ".env" if len(here.parents) > 1 else None,
        here.parents[2] / ".env" if len(here.parents) > 2 else None,
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p
    for parent in [here, *here.parents]:
        p = parent / ".env"
        if p.is_file():
            return p
        if parent.name == "wipthand" or (parent / "codes").is_dir():
            break
    return None


def load_dotenv(path: Optional[Path] = None, *, override: bool = False) -> Path | None:
    """Parse ``.env`` into ``os.environ``. Returns path loaded, or None."""
    env_path = path or find_dotenv()
    if env_path is None or not env_path.is_file():
        return None
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = val
    return env_path


def env(key: str, default: str = "") -> str:
    load_dotenv()
    return os.environ.get(key, default)
