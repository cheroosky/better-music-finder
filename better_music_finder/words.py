"""Check a song by its sung words. This is how a cover can be proven.

Optional: needs faster-whisper. The words are read on this computer.
The letter comparison is adapted from HearShape (MIT, see THIRD_PARTY.md).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .audio import RATE, change, off_tune
from .guesses import Edit, ranked_edits

# On 10 real covers at 3 speeds the right song shared 0.26 to 0.97 of its
# letters, and a wrong one at most 0.18, given at least this many pieces.
SAME_WORDS, LEAST_PIECES = 0.25, 15
_COVER = re.compile(r"[(\[][^)\]]*\b(?:cover|live|acoustic|karaoke|lyrics?|official|video|audio)\b[^)\]]*[)\]]"
                    r"|\b(?:acoustic |piano |guitar )?cover(?:ed)?\b(?: by\b.*)?", re.I)
_model = None


def available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def share(heard: str, lyrics: str) -> float:
    """How much of what was heard occurs in the lyrics, from 0 to 1."""
    heard, lyrics = _letters(heard), _letters(lyrics)
    # One Chinese, Japanese or Korean character says as much as two letters.
    size = 3 if sum(c > "\u2e80" for c in heard) * 2 > len(heard) else 6
    pieces = {heard[i:i + size] for i in range(len(heard) - size + 1)}
    if len(pieces) < LEAST_PIECES:
        return 0.0
    return sum(piece in lyrics for piece in pieces) / len(pieces)


def read(samples: np.ndarray, say: Callable[[str], None] = lambda text: None) -> list[str]:
    """What is sung, read once per likely edit with that edit undone."""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        say("Getting ready to read the words. The first time downloads 140 MB")
        _model = WhisperModel("base", device="cpu", compute_type="int8",
                              cpu_threads=min(6, os.cpu_count() or 4))
    say("Reading the words")
    samples = samples[:30 * RATE]
    found = []
    for edit in [Edit(1, 1), *ranked_edits(off_tune(samples)[0])[:3]]:
        parts, _ = _model.transcribe(change(samples, 1 / edit.pitch, 1 / edit.tempo, 16000),
                                     beam_size=1, temperature=0, without_timestamps=True,
                                     condition_on_previous_text=False)
        found.append(" ".join(part.text.strip() for part in parts))
    return found


@dataclass(frozen=True)
class Lyrics:
    title: str
    artist: str
    text: str


def search(name: str) -> list[Lyrics]:
    """Songs with this name on LRCLIB, a free lyrics site. Best effort."""
    words = " ".join(_COVER.sub(" ", name).split()).strip(" -–|")
    if not words:
        return []
    request = urllib.request.Request(
        "https://lrclib.net/api/search?" + urllib.parse.urlencode({"q": words[:120]}),
        headers={"User-Agent": "better-music-finder"})
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            found = json.loads(answer.read(5_000_000))
        return [Lyrics(s["trackName"], s["artistName"], s["plainLyrics"])
                for s in found if s.get("plainLyrics")]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def match(heard: list[str], songs: list[Lyrics]) -> Lyrics | None:
    """The song whose words were sung. Many entries are copies by other artists,
    so the most common artist among the matches is given."""
    good = [song for song in songs if max((share(h, song.text) for h in heard), default=0) >= SAME_WORDS]
    if not good:
        return None
    artist, _ = Counter(song.artist for song in good).most_common(1)[0]
    song = next(song for song in good if song.artist == artist)
    title = re.sub(rf"^{re.escape(artist)}\s+[-–—]\s+", "", song.title, flags=re.I)
    return Lyrics(title, artist, song.text)
