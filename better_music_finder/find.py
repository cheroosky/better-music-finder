"""Work out which song a clip is, and what was done to it."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import store, words
from .audio import RATE, Clip, change, off_tune, to_wav
from .compare import Likeness, compare, picture
from .guesses import Edit, ranked_edits
from .history import History
from .shazam import LookupFailed, Shazam
from .tone import effects, goes_round, tone

LOOKUP_RATE = 16000
LOOKUP_SECONDS = 12
GUESSES_PER_LOOKUP = 4
# In tests the right song scored 0.42 or more, and a wrong one 0.18 or less.
SAME_RECORDING = 0.28
CLEAR = 0.5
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
    # lookups agree. "words": the sung words match, but not the recording.
    # "unsure": one lookup said so. "": nothing found.
    certainty: str = ""
    score: float = 0.0  # likeness to the real recording, when confirmed
    speed: float | None = None  # known only when confirmed
    semitones: float | None = None
    heard_as: str = ""  # the edited release it was first recognised as
    effects: list[str] = field(default_factory=list)  # bass boosted, muffled, 8D
    artwork: str = ""
    mixed_with: list[str] = field(default_factory=list)  # other songs in a mashup
    lookups: int = 0
    problem: str = ""
    maybe: list[str] = field(default_factory=list)


class Finder:
    def __init__(self, shazam: Shazam | None = None, say: Callable[[str], None] = lambda text: None,
                 search: Callable[..., list[store.Song]] = store.search,
                 search_more: Iterable[Callable[..., list[store.Song]]] = (
                     store.search_deezer, store.search_soundcloud),
                 preview: Callable[[str], store.Recording | None] = store.preview,
                 history: History | None = None, words: Any = words,
                 most_lookups: int = 11) -> None:
        self.say = say
        self.shazam = shazam or Shazam(say)
        self.search, self.search_more, self.preview = search, tuple(search_more), preview
        self.history, self.words = history, words
        self.most_lookups = most_lookups
        self._previews: dict[str, store.Recording | None] = {}

    # Checking against the real recording -------------------------------------
    def _fits(self, address: str) -> Likeness | None:
        if not address:
            return None
        if address not in self._previews:
            self._previews[address] = self.preview(address)
        recording = self._previews[address]
        return self._compare(recording.picture) if recording else None

    def _compare(self, recording: np.ndarray) -> Likeness | None:
        likes = [compare(clip, recording) for clip in self.pictures]
        best = max(likes, key=lambda one: one.score)
        return best if best.score >= SAME_RECORDING else None

    def _effects(self, like: Likeness, sound: np.ndarray) -> list[str]:
        # Talking over the song changes its tone, so only a clear match is judged.
        return effects(tone(self.samples), sound, like.semitones) if like.score >= CLEAR else []

    def _confirmed(self, like: Likeness, title: str, artist: str, link: str,
                   address: str, artwork: str = "") -> Result:
        result = Result(title, artist, link, "confirmed", like.score, like.speed,
                        like.semitones, artwork=artwork)
        recording = self._previews.get(address)
        if recording is None:
            return result
        result.effects = self._effects(like, recording.tone)
        if self.history:
            self.history.remember({"title": title, "artist": artist, "link": link,
                                   "artwork": artwork}, recording.picture, recording.tone)
        return result

    def _seen_before(self) -> Result | None:
        """Songs found earlier are compared first. This needs no internet."""
        known = self.history.known() if self.history else []
        with ThreadPoolExecutor(4) as pool:
            likes = list(pool.map(self._compare, [recording for _, recording, _ in known]))
        fits = [(like, song, sound) for like, (song, _, sound) in zip(likes, known) if like]
        if not fits:
            return None
        like, song, sound = max(fits, key=lambda fit: fit[0].score)
        return Result(song["title"], song["artist"], song["link"], "confirmed", like.score, like.speed,
                      like.semitones, artwork=song.get("artwork", ""),
                      effects=self._effects(like, sound))

    def _by_words(self, name: str) -> Result | None:
        """A song with this name whose words are sung in the clip."""
        if not self.words.available():
            return None
        songs = self.words.search(name)
        if not songs:
            return None
        if self._heard_words is None:
            self._heard_words = self.words.read(self.samples, self.say)
        found = self.words.match(self._heard_words, songs)
        return Result(found.title, found.artist, "", "words") if found else None

    def _by_name(self, *names: str) -> Result | None:
        """A song with one of these names that really is in the clip, or the songs of a mashup.

        Every name is tried on one site before the next, official releases first.
        Someone's mashup on SoundCloud also contains the song, but is not the answer."""
        names = tuple(name for name in dict.fromkeys(names) if name.casefold() not in self._searched)
        self._searched.update(name.casefold() for name in names)
        for search in (self.search, *self.search_more):
            for name in names:
                if found := self._one_by_name(name, search):
                    # The clip may be just one of the songs, which then fits better.
                    parts = self._parts_by_name([name])
                    if parts and parts.score > found.score + 0.05:
                        return parts
                    if search is not self.search:
                        # An upload is often named "Artist - Title" and may be an official song.
                        name = " ".join(re.sub(r"[(\[][^)\]]*[)\]]", " ", plain_title(found.title)).split())
                        official = self._one_by_name(name, self.search) if name else None
                        if official and official.score > found.score - 0.15:
                            return official
                    return found
        return self._parts_by_name(names)

    def _parts_by_name(self, names: Iterable[str]) -> Result | None:
        found: dict[str, Result] = {}
        for part in dict.fromkeys(part for name in names for part in parts_of(name)):
            if song := self._one_by_name(part, self.search):
                found.setdefault(f"{song.title} by {song.artist}", song)
        if not found:
            return None
        best = max(found, key=lambda name: found[name].score)
        found[best].mixed_with = [name for name in found if name != best]
        return found[best]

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
        return self._confirmed(like, song.title, song.artist, song.link, song.preview, song.artwork)

    # Lookups ------------------------------------------------------------------
    @staticmethod
    def _plain(samples: np.ndarray) -> bytes:
        length = LOOKUP_SECONDS * RATE
        begin = max(0, len(samples) - length) // 2
        return to_wav(change(samples[begin:begin + length], 1, 1, LOOKUP_RATE), LOOKUP_RATE)

    @staticmethod
    def _part(samples: np.ndarray, share: float, seconds: float) -> np.ndarray:
        length = int(seconds * RATE)
        begin = int(max(0, len(samples) - length) * share)
        return samples[begin:begin + length]

    def _undone(self, samples: np.ndarray, edits: list[Edit], share: float) -> bytes:
        """The same part of the clip with each edit undone, one after another."""
        each = LOOKUP_SECONDS / len(edits)
        pieces = []
        for edit in edits:
            part = self._part(samples, share, each / edit.tempo + 0.2)
            piece = change(part, 1 / edit.pitch, 1 / edit.tempo, LOOKUP_RATE)
            pieces.append(piece[:int(each * LOOKUP_RATE)])
        return to_wav(np.concatenate(pieces), LOOKUP_RATE)

    def find(self, clip: Clip, names: Iterable[str] = ()) -> Result:
        """`names` are guesses from elsewhere, such as comments. They are only
        believed when the recording or the sung words match."""
        result = self._find(clip, list(names))
        if clip.left is not None and clip.right is not None and goes_round(clip.left, clip.right):
            result.effects.append("8D")
        if self.history and result.title:
            self.history.add({**asdict(result), "edit": edit_in_words(result)})
        return result

    def _find(self, clip: Clip, names: list[str]) -> Result:
        self.samples = clip.samples
        self._searched: set[str] = set()
        self._heard_words: list[str] | None = None
        self.no_voice = clip.without_voice()
        self.pictures = [picture(clip.samples)]
        if self.no_voice is not None:
            self.pictures.append(picture(self.no_voice))
        if found := self._seen_before():
            return found
        if names:
            self.say("Checking " + ", ".join(f"“{name}”" for name in names[:4]))
        if found := self._by_name(*[plain_title(name) or name for name in names]):
            return found
        # Matching words settle the song, but one lookup may still find the very recording.
        sung = next((found for name in names
                     if (found := self._by_words(plain_title(name) or name))), None)
        self._most = 1 if sung else self.most_lookups + (3 if self.no_voice is not None else 0)

        self.votes: dict[str, int] = {}
        self.first: dict[str, Result] = {}
        problem = ""
        started = self.shazam.count
        try:
            found = self._look_up()
        except LookupFailed as failure:
            found, problem = None, str(failure)
        if found is None and sung and not self._settled():
            found = sung
        if found is None:
            found = Result(problem=problem)
            if self.votes:
                key = max(self.votes, key=self.votes.__getitem__)
                if self.votes[key] < 2 and (sung := self._by_words(bare_title(self.first[key].title))):
                    sung.lookups = self.shazam.count - started
                    return sung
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
            return self._confirmed(like, heard.title, heard.artist, heard.link, heard.preview,
                                   heard.artwork)
        if edited:
            self.say(f"Heard “{heard.title}”, looking for the original")
        if found := self._by_name(f"{title} {heard.artist}", title, bare_title(title)):
            found.heard_as = heard.title if edited else ""
            return found
        key = title.casefold()
        self.first.setdefault(key, Result(title, heard.artist, heard.link, artwork=heard.artwork,
                                          heard_as=heard.title if edited else ""))
        sure = bool(like) or (untouched and heard.skew <= EXACT)
        self.votes[key] = self.votes.get(key, 0) + (2 if sure else 1)
        return None

    def _settled(self) -> bool:
        return any(count >= 2 for count in self.votes.values())

    def _look_up(self) -> Result | None:
        started = self.shazam.count
        self.say("Listening")
        found = self._weigh(self._plain(self.samples), untouched=True)
        if found or (self._settled() and self.no_voice is None):
            return found
        for number, (sound, group) in enumerate(self._plan()):
            if self._settled() and number:
                return None
            # A new name is checked again on another part before moving on.
            for share in ((0.5, 0.0, 1.0)[number % 3], (1.0, 1.0, 0.0)[number % 3]):
                if self.shazam.count - started >= self._most:
                    return None
                if sound is self.no_voice:
                    self.say("Trying without the voice")
                else:
                    self.say("Trying " + ", ".join(describe(e.tempo, 12 * np.log2(e.pitch))
                                                   for e in group))
                before = dict(self.votes)
                wav = self._undone(sound, group, share) if group else self._plain(sound)
                if found := self._weigh(wav):
                    return found
                if self._settled() or self.votes == before or not group:
                    break
        return None

    def _plan(self) -> list[tuple[np.ndarray, list[Edit]]]:
        """What to look up, best first: a sound, and the edits to undo in one lookup."""
        edits = ranked_edits(off_tune(self.samples)[0])
        groups = [edits[i:i + GUESSES_PER_LOOKUP] for i in range(0, len(edits), GUESSES_PER_LOOKUP)]
        plan = [(self.samples, group) for group in groups]
        if self.no_voice is not None:
            # The voice may hide the tuning, so the rest is measured by itself.
            quiet = ranked_edits(off_tune(self.no_voice)[0])
            plan[3:3] = [(self.no_voice, quiet[4:8])]
            plan[2:2] = [(self.no_voice, quiet[:4])]
            plan[0 if self._settled() else 1:0 if self._settled() else 1] = [(self.no_voice, [])]
        return plan


def edit_in_words(result: Result) -> str:
    edit = describe(result.speed, result.semitones or 0) if result.speed is not None else ""
    if result.effects:
        edit = ", ".join([*([edit] if edit and edit != "normal speed" else []), *result.effects])
    return edit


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
