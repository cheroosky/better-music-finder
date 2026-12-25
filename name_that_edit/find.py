"""Work out which song a clip is, and what was done to it."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import store
from .audio import RATE, change, off_tune, to_wav
from .compare import Likeness, compare, picture
from .guesses import Edit, ranked_edits
from .shazam import LookupFailed, Shazam

LOOKUP_RATE = 16000
LOOKUP_SECONDS = 12
GUESSES_PER_LOOKUP = 4
# In tests the right song scored 0.42 or more, and a wrong one 0.18 or less.
SAME_RECORDING = 0.28
# A plain lookup this close to the right speed is rarely wrong.
EXACT = 0.001

_EDIT_WORDS = (r"sped[\s-]*up|speed(?:ed)?[\s-]*up|slowed(?:\s*(?:down|\+|&|and|n)\s*reverb)?|"
               r"nightcore|reverb(?:ed)?|daycore|bass\s*boost(?:ed)?|8d(?:\s*audio)?|"
               r"(?:ultra|super|extra)\s*slowed|pitched(?:\s*(?:up|down))?|tiktok\s*(?:version|remix|edit)")
_EDITED = re.compile(rf"\b(?:{_EDIT_WORDS})\b", re.I)


_MIXED = re.compile(r"\s+(?:x|×|\+|vs\.?)\s+|\s*/\s*", re.I)


def parts_of(name: str) -> list[str]:
    """The songs a mashup name like "A x B" is made of."""
    parts = [part.strip() for part in _MIXED.split(name) if len(part.strip()) >= 3]
    return parts[:3] if len(parts) > 1 else []


def plain_title(title: str) -> str:
    """The title without "(Sped Up)" and the like."""
    title = re.sub(rf"[\(\[][^)\]]*\b(?:{_EDIT_WORDS})\b[^)\]]*[\)\]]", " ", title, flags=re.I)
    title = _EDITED.sub(" ", title)
    title = re.sub(r"\b(?:version|remix)\s*$", " ", title, flags=re.I) if not title.strip() else title
    return " ".join(title.split()).strip(" -–+|~")


def bare_title(title: str) -> str:
    """The title without brackets or anything after a dash. Remixes and covers
    are often named that way, and the original may be what is in the clip."""
    return " ".join(re.split(r"[(\[]|\s[-–]\s", title)[0].split()) or title


@dataclass
class Result:
    title: str = ""
    artist: str = ""
    link: str = ""
    # "confirmed": it matches the real recording. "likely": two separate
    # lookups agree. "unsure": one lookup said so. "": nothing found.
    certainty: str = ""
    speed: float | None = None  # known only when confirmed
    semitones: float | None = None
    heard_as: str = ""  # the edited release it was first recognised as
    mixed_with: list[str] = field(default_factory=list)  # other songs in a mashup
    lookups: int = 0
    problem: str = ""
    maybe: list[str] = field(default_factory=list)


class Finder:
    def __init__(self, shazam: Shazam | None = None, say: Callable[[str], None] = lambda text: None,
                 search: Callable[..., list[store.Song]] = store.search,
                 search_more: Callable[..., list[store.Song]] = store.search_soundcloud,
                 preview: Callable[[str], np.ndarray | None] = store.preview_picture,
                 most_lookups: int = 11) -> None:
        self.say = say
        self.shazam = shazam or Shazam(say)
        self.search, self.search_more, self.preview = search, search_more, preview
        self.most_lookups = most_lookups
        self._previews: dict[str, np.ndarray | None] = {}

    # Checking against the real recording -------------------------------------
    def _fits(self, address: str) -> Likeness | None:
        if not address:
            return None
        if address not in self._previews:
            self._previews[address] = self.preview(address)
        recording = self._previews[address]
        if recording is None:
            return None
        like = compare(self.clip_picture, recording)
        return like if like.score >= SAME_RECORDING else None

    def _by_name(self, words: str) -> Result | None:
        """A song with this name that really is in the clip, or the songs of a mashup."""
        if words.casefold() in self._searched:
            return None
        self._searched.add(words.casefold())
        for search in (self.search, self.search_more):
            if found := self._one_by_name(words, search):
                return found
        found = [song for part in parts_of(words) if (song := self._one_by_name(part, self.search))]
        if not found:
            return None
        names = dict.fromkeys(f"{song.title} by {song.artist}" for song in found)
        found[0].mixed_with = list(names)[1:]
        return found[0]

    def _one_by_name(self, words: str, search: Callable[..., list[store.Song]]) -> Result | None:
        songs = search(words)
        with ThreadPoolExecutor(4) as pool:  # downloads mostly wait
            likes = list(pool.map(self._fits, [song.preview for song in songs]))
        fits = [(like, song) for like, song in zip(likes, songs) if like]
        # Prefer the original over an edited release of the same recording.
        fits.sort(key=lambda fit: (bool(_EDITED.search(fit[1].title)), -fit[0].score))
        if not fits:
            return None
        like, song = fits[0]
        return Result(song.title, song.artist, song.link, "confirmed", like.speed, like.semitones)

    # Lookups ------------------------------------------------------------------
    def _part(self, share: float, seconds: float) -> np.ndarray:
        length = int(seconds * RATE)
        begin = int(max(0, len(self.samples) - length) * share)
        return self.samples[begin:begin + length]

    def _undone(self, edits: Iterable[Edit], share: float) -> bytes:
        """The same part of the clip with each edit undone, one after another."""
        edits = list(edits)
        each = LOOKUP_SECONDS / len(edits)
        pieces = []
        for edit in edits:
            part = self._part(share, each / edit.tempo + 0.2)
            piece = change(part, 1 / edit.pitch, 1 / edit.tempo, LOOKUP_RATE)
            pieces.append(piece[:int(each * LOOKUP_RATE)])
        return to_wav(np.concatenate(pieces), LOOKUP_RATE)

    def find(self, samples: np.ndarray, names: Iterable[str] = ()) -> Result:
        """`names` are guesses from elsewhere, such as comments. They are only
        believed when the recording matches."""
        self.samples = samples
        self._searched: set[str] = set()
        self.clip_picture = picture(samples)
        for name in names:
            self.say(f"Checking “{name}”")
            if found := self._by_name(plain_title(name) or name):
                return found

        self.votes: dict[str, int] = {}
        self.first: dict[str, Result] = {}
        problem = ""
        started = self.shazam.count
        try:
            found = self._look_up()
        except LookupFailed as failure:
            found, problem = None, str(failure)
        if found is None:
            found = Result(problem=problem)
            if self.votes:
                key = max(self.votes, key=self.votes.__getitem__)
                found = self.first[key]
                found.certainty = "likely" if self.votes[key] >= 2 else "unsure"
                found.problem = problem
        found.maybe = [f"{r.title} by {r.artist}" for r in self.first.values()
                       if plain_title(r.title).casefold() != plain_title(found.title).casefold()]
        found.lookups = self.shazam.count - started
        return found

    def _weigh(self, wav: bytes, untouched: bool = False) -> Result | None:
        """Ask once. Returns a result only when it needs no more proof."""
        heard = self.shazam.ask(wav)
        if heard is None:
            return None
        title = plain_title(heard.title) or heard.title
        edited = title != heard.title
        like = self._fits(heard.preview)
        if like and not edited:
            return Result(heard.title, heard.artist, heard.link, "confirmed",
                          like.speed, like.semitones)
        if edited:
            self.say(f"Heard “{heard.title}”, looking for the original")
        for words in dict.fromkeys([f"{title} {heard.artist}", title, bare_title(title)]):
            if found := self._by_name(words):
                found.heard_as = heard.title if edited else ""
                return found
        key = title.casefold()
        self.first.setdefault(key, Result(title, heard.artist, heard.link,
                                          heard_as=heard.title if edited else ""))
        sure = bool(like) or (untouched and heard.skew <= EXACT)
        self.votes[key] = self.votes.get(key, 0) + (2 if sure else 1)
        return None

    def _settled(self) -> bool:
        return any(count >= 2 for count in self.votes.values())

    def _look_up(self) -> Result | None:
        started = self.shazam.count
        self.say("Listening")
        found = self._weigh(to_wav(change(self._part(0.5, LOOKUP_SECONDS), 1, 1, LOOKUP_RATE),
                                   LOOKUP_RATE), untouched=True)
        if found or self._settled():
            return found
        offset, _ = off_tune(self.samples)
        edits = ranked_edits(offset)
        groups = [edits[i:i + GUESSES_PER_LOOKUP] for i in range(0, len(edits), GUESSES_PER_LOOKUP)]
        for number, group in enumerate(groups):
            # A new name is checked again on another part before moving on.
            for share in ((0.5, 0.0, 1.0)[number % 3], (1.0, 1.0, 0.0)[number % 3]):
                if self.shazam.count - started >= self.most_lookups:
                    return None
                self.say("Trying " + ", ".join(describe(e.tempo, 12 * np.log2(e.pitch))
                                               for e in group))
                before = dict(self.votes)
                found = self._weigh(self._undone(group, share))
                if found or self._settled():
                    return found
                if self.votes == before:
                    break
        return None


def describe(speed: float, semitones: float) -> str:
    """An edit in plain words."""
    expected = 12 * np.log2(speed)
    if abs(speed - 1) < 0.012 and abs(semitones) < 0.5:
        return "normal speed"
    if abs(expected - semitones) <= 0.5:
        return f"{'sped up' if speed > 1 else 'slowed'} to {speed:.2f}x"
    words = []
    if abs(speed - 1) >= 0.012:
        words.append(f"{speed:.2f}x speed")
    if abs(semitones) >= 0.5:
        size = f"{abs(semitones):.0f}"
        words.append(f"pitch {'up' if semitones > 0 else 'down'} {size} "
                     f"semitone{'' if size == '1' else 's'}")
    return ", ".join(words) if words else "normal speed"
