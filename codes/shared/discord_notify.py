"""Brief Discord webhook notifications for training milestones."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Optional

from .env_loader import env, load_dotenv

_MAX_WORDS = 100


def _trim_words(text: str, max_words: int = _MAX_WORDS) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).rstrip(".,;") + "…"


def discord_enabled() -> bool:
    load_dotenv()
    flag = env("DISCORD_ENABLED", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return bool(env("DISCORD_WEBHOOK_URL", "").strip())


def notify_discord(message: str, *, title: Optional[str] = None) -> bool:
    """POST a short milestone message. Returns True on success. Never raises."""
    if not discord_enabled():
        return False
    url = env("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return False
    body = _trim_words(message if not title else f"**{title}**\n{message}")
    payload = {"content": body[:1900]}  # Discord hard limit ~2000
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "wipthand-train-bot"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  [WARN] Discord notify failed: {exc}")
        return False
