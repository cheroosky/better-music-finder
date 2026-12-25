"""Find songs by name in Apple's public search, and fetch their previews."""

from __future__ import annotations

import json
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

from .audio import AudioError, load
from .compare import picture


@dataclass(frozen=True)
class Song:
    title: str
    artist: str
    preview: str
    link: str = ""


def _get(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("not a web address")
    with urllib.request.urlopen(url, timeout=20) as answer:
        return answer.read(20_000_000)


def search(words: str, limit: int = 8) -> list[Song]:
    """Best effort: a failed search is the same as finding nothing."""
    query = urllib.parse.urlencode({"term": words[:120], "entity": "song", "limit": limit})
    try:
        found = json.loads(_get(f"https://itunes.apple.com/search?{query}"))["results"]
        return [Song(s["trackName"], s["artistName"], s["previewUrl"], s.get("trackViewUrl", ""))
                for s in found if s.get("previewUrl")]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def preview_picture(address: str) -> np.ndarray | None:
    try:
        with tempfile.NamedTemporaryFile(suffix=".m4a") as file:
            file.write(_get(address))
            file.flush()
            return picture(load(file.name, 40))
    except (OSError, ValueError, AudioError):
        return None
