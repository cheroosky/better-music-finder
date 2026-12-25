"""Find songs by name on Apple's site, Deezer and SoundCloud, and fetch them to compare."""

from __future__ import annotations

import json
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import AudioError, load
from .compare import picture
from .tone import tone


LONGEST = 420  # seconds; longer ones are mostly mixes and loops


@dataclass(frozen=True)
class Song:
    title: str
    artist: str
    preview: str
    link: str = ""
    artwork: str = ""


@dataclass(frozen=True)
class Recording:
    picture: np.ndarray
    tone: np.ndarray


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
        return [Song(s["trackName"], s["artistName"], s["previewUrl"], s.get("trackViewUrl", ""),
                     s.get("artworkUrl100", "").replace("100x100", "300x300"))
                for s in found if s.get("previewUrl")]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def search_deezer(words: str, limit: int = 8) -> list[Song]:
    query = urllib.parse.urlencode({"q": words[:120], "limit": limit})
    try:
        found = json.loads(_get(f"https://api.deezer.com/search?{query}"))["data"]
        return [Song(s["title"], s["artist"]["name"], s["preview"], s.get("link", ""),
                     s.get("album", {}).get("cover_medium", "")) for s in found if s.get("preview")]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def search_soundcloud(words: str, limit: int = 6) -> list[Song]:
    """Edits, mashups and small artists are often only here. Best effort too."""
    import yt_dlp

    from .sources import Quiet

    options = {"quiet": True, "extract_flat": True, "logger": Quiet(), "socket_timeout": 20}
    try:
        with yt_dlp.YoutubeDL(options) as loader:
            found = loader.extract_info(f"scsearch{limit}:{words[:120]}", download=False)
        return [Song(s["title"], s.get("uploader") or "someone on SoundCloud", s["webpage_url"],
                     s["webpage_url"])
                for s in found.get("entries") or []
                if s and s.get("title") and _on_soundcloud(s.get("webpage_url") or "")
                and 20 <= (s.get("duration") or 0) <= LONGEST]
    except (yt_dlp.utils.YoutubeDLError, OSError, AttributeError, TypeError):
        return []


def _on_soundcloud(address: str) -> bool:
    return address.startswith("https://soundcloud.com/")


def _whole_track(address: str) -> Recording | None:
    import yt_dlp

    from .sources import Quiet

    with tempfile.TemporaryDirectory(prefix="better-music-finder-") as folder:
        options = {"format": "bestaudio/best", "outtmpl": f"{folder}/track.%(ext)s", "quiet": True,
                   "noprogress": True, "noplaylist": True, "logger": Quiet(), "socket_timeout": 20,
                   "max_filesize": 60_000_000}
        try:
            with yt_dlp.YoutubeDL(options) as loader:
                loader.download([address])
            return _recording(load(next(Path(folder).iterdir()), LONGEST))
        except (yt_dlp.utils.YoutubeDLError, OSError, StopIteration, AudioError):
            return None


def _recording(samples: np.ndarray) -> Recording:
    return Recording(picture(samples), tone(samples))


def preview(address: str) -> Recording | None:
    if _on_soundcloud(address):
        return _whole_track(address)
    try:
        with tempfile.NamedTemporaryFile(suffix=".m4a") as file:
            file.write(_get(address))
            file.flush()
            return _recording(load(file.name, 40))
    except (OSError, ValueError, AudioError):
        return None
