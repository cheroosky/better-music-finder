"""Ask Shazam, slowly enough that it keeps answering."""

from __future__ import annotations

import asyncio
import json
import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Measured in December 2026: about three lookups a minute, then it refuses.
AT_ONCE, WINDOW = 3, 60.0


class LookupFailed(RuntimeError):
    """Shazam could not be asked. This is not the same as "no match"."""


@dataclass(frozen=True)
class Heard:
    title: str
    artist: str
    link: str
    preview: str
    skew: float  # how far off speed the clip still was, 0.01 for 1 %
    artwork: str = ""


def _cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "better-music-finder" / "lookups.json"


def parse(answer: dict) -> Heard | None:
    track = answer.get("track") or {}
    if not track.get("title"):
        return None
    actions = (track.get("hub") or {}).get("actions") or []
    preview = next((a["uri"] for a in actions if str(a.get("uri", "")).startswith("https://")), "")
    match = (answer.get("matches") or [{}])[0]
    skew = max(abs(match.get("timeskew") or 0), abs(match.get("frequencyskew") or 0))
    return Heard(track["title"].strip(), (track.get("subtitle") or "").strip(),
                 track.get("url") or "", preview, skew,
                 (track.get("images") or {}).get("coverart") or "")


class Shazam:
    def __init__(self, say: Callable[[str], None] = lambda text: None,
                 send: Callable[[bytes], dict] | None = None, cache: Path | None = None,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.say, self.send, self.cache = say, send or _send, cache or _cache()
        self.clock, self.sleep = clock, sleep
        self.count = 0

    def _recent(self) -> list[float]:
        try:
            times = [float(t) for t in json.loads(self.cache.read_text())]
        except (OSError, ValueError, TypeError):
            return []
        now = self.clock()
        return [t for t in times if 0 <= now - t < WINDOW]

    def _take_turn(self) -> None:
        recent = self._recent()
        if len(recent) >= AT_ONCE:
            wait = WINDOW - (self.clock() - recent[-AT_ONCE])
            self.say(f"Waiting {wait:.0f} s, Shazam only allows a few lookups a minute")
            self.sleep(wait)
        try:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            self.cache.write_text(json.dumps([*self._recent(), self.clock()]))
        except OSError:
            pass  # only the memory of earlier runs is lost

    def ask(self, wav: bytes) -> Heard | None:
        from shazamio import RateLimited

        for attempt in range(4):
            self._take_turn()
            try:
                answer = self.send(wav)
            except RateLimited:
                if attempt == 3:
                    break
                self.say("Shazam asked for a break, waiting 30 s")
                self.sleep(30)
                continue
            except Exception as problem:
                raise LookupFailed(f"Shazam could not be reached: {type(problem).__name__}: "
                                   f"{problem}") from problem
            self.count += 1
            return parse(answer)
        raise LookupFailed("Shazam is refusing lookups for now. Try again in a few minutes.")


def _send(wav: bytes) -> dict:
    from aiohttp_retry import ExponentialRetry
    from shazamio import HTTPClient
    from shazamio import Shazam as Client

    async def go() -> dict:
        async with HTTPClient(retry_options=ExponentialRetry(attempts=1)) as http:
            return await asyncio.wait_for(Client(http_client=http).recognize(wav), 25)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        answer = asyncio.run(go())
    if not isinstance(answer, dict) or not ("matches" in answer or "track" in answer):
        raise ValueError("unexpected answer")
    return answer
