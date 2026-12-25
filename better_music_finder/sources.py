"""Get audio from a link or from what the computer is playing."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .audio import RATE, AudioError, Clip, load_clip


# What TikTok calls a sound someone uploaded, which says nothing about the song.
_UPLOADED = re.compile(r"\b(?:original (?:sound|audio)|(?:som|son|sonido|audio) original|suono originale|"
                       r"originalton|orijinal ses|suara asli|oryginalny dźwięk|оригинальный звук)\b"
                       r"|オリジナル楽曲|原声|오리지널 사운드|nhạc nền", re.I)


def is_link(text: str) -> bool:
    return bool(re.match(r"https?://[^\s/]+", text, re.I))


def names_from(info: dict) -> list[str]:
    """Song names the page itself gives."""
    names = []
    track = str(info.get("track") or "")
    artist = ", ".join(info.get("artists") or []) or str(info.get("artist") or "")
    if track and not _UPLOADED.search(track):
        names.append(f"{track} {artist}".strip())
    # A TikTok or Instagram caption is seldom the name of the song.
    if re.search(r"youtube|soundcloud", str(info.get("extractor") or ""), re.I) and info.get("title"):
        names.append(str(info["title"]))
    return names


def from_link(link: str) -> tuple[Clip, list[str]]:
    """The audio, and names to check. Nothing downloaded is kept."""
    import yt_dlp

    from .comments import read_hints

    with tempfile.TemporaryDirectory(prefix="better-music-finder-") as folder:
        options = {
            "format": "bestaudio/best", "outtmpl": f"{folder}/audio.%(ext)s", "quiet": True,
            "no_warnings": True, "noprogress": True, "noplaylist": True, "playlist_items": "1",
            "max_filesize": 300_000_000, "logger": Quiet(),
        }
        try:
            with yt_dlp.YoutubeDL(options) as loader:
                info = loader.extract_info(link, download=True) or {}
        except yt_dlp.utils.DownloadError as problem:
            reason = re.sub(r"^(?:\x1b\[[\d;]*m)?ERROR:(?:\x1b\[0m)?\s*", "", str(problem))
            raise AudioError(f"the link could not be opened: {reason[:200]}") from None
        info = next((e for e in info.get("entries") or [] if e), info)
        files = [f for f in Path(folder).iterdir() if f.suffix != ".part"]
        if not files:
            raise AudioError("the link has no audio, or it is too large")
        clip = load_clip(files[0])
    names = names_from(info)
    if (urlsplit(link).hostname or "").endswith("tiktok.com"):
        names += read_hints(str(info.get("id") or ""), info.get("webpage_url") or link)
    return clip, names


class Quiet:
    def debug(self, text: str) -> None: ...
    warning = error = info = debug


class Listener:
    """Keeps the last half minute in memory. Nothing is written to disk."""

    KEEP = 30

    def __init__(self, microphone: bool = False) -> None:
        if not shutil.which("pw-record"):
            raise AudioError("listening needs PipeWire's pw-record")
        command = ["pw-record", "--raw", "--format", "f32", "--rate", str(RATE), "--channels", "2"]
        if not microphone:
            command += ["-P", "{ stream.capture.sink=true }"]
        self._parts: deque[bytes] = deque()
        self._size = 0
        self._lock = threading.Lock()
        self._process = subprocess.Popen([*command, "-"], stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._process.stdout
        whole = self.KEEP * RATE * 8
        while part := self._process.stdout.read(8 * 4096):
            with self._lock:
                self._parts.append(part)
                self._size += len(part)
                while self._size - len(self._parts[0]) >= whole:
                    self._size -= len(self._parts.popleft())

    @property
    def running(self) -> bool:
        return self._process.poll() is None

    @property
    def seconds(self) -> float:
        return self._size / RATE / 8

    def last(self, seconds: float) -> Clip:
        with self._lock:
            data = b"".join(self._parts)
        both = np.frombuffer(data[:len(data) // 8 * 8], np.float32).reshape(-1, 2)
        both = both[-int(seconds * RATE):]
        if len(both) < 3 * RATE:
            raise AudioError("nothing was recorded")
        if np.abs(both).max() < 1e-4:
            raise AudioError("it was silent. Is something playing?")
        # The computer's own sound can be louder than full scale.
        return Clip.from_sides(both / max(1.0, float(np.abs(both).max())))

    def close(self) -> None:
        if self.running:
            self._process.terminate()
            try:
                self._process.wait(3)
            except subprocess.TimeoutExpired:
                self._process.kill()


def listen(seconds: float = 15, microphone: bool = False) -> Clip:
    """Record what the computer plays, or the microphone."""
    listener = Listener(microphone)
    try:
        limit = time.monotonic() + seconds + 3
        while listener.seconds < seconds and listener.running and time.monotonic() < limit:
            time.sleep(0.05)
        return listener.last(seconds)
    finally:
        listener.close()


def names_playing() -> list[str]:
    """Titles that players and browsers say they are playing now."""
    names = []
    for line in _bus("list", "--no-legend").splitlines():
        player = line.split(" ", 1)[0]
        if not player.startswith("org.mpris.MediaPlayer2."):
            continue
        place = [player, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player"]
        try:
            if json.loads(_bus("--json=short", "get-property", *place, "PlaybackStatus"))["data"] != "Playing":
                continue
            data = json.loads(_bus("--json=short", "get-property", *place, "Metadata"))["data"]
            names += _names_from_player(data)
        except (ValueError, KeyError, TypeError):
            continue
    return list(dict.fromkeys(names))[:4]


def _names_from_player(data: dict) -> list[str]:
    title = str((data.get("xesam:title") or {}).get("data") or "")
    artists = (data.get("xesam:artist") or {}).get("data") or []
    title = re.sub(r"\s+[-–—|]\s+(?:YouTube(?: Music)?|SoundCloud|TikTok|Spotify|Twitch)\s*$", "", title)
    title = re.sub(r"^\(\d+\)\s*", "", title).strip()
    if len(title) < 2 or title.casefold() in ("youtube", "tiktok", "soundcloud", "advertisement"):
        return []
    # A browser gives the channel as the artist, so the title is tried alone too.
    return [f"{title} {artists[0]}".strip(), title] if artists and artists[0] else [title]


def _bus(*arguments: str) -> str:
    try:
        done = subprocess.run(["busctl", "--user", *arguments], capture_output=True, text=True,
                              timeout=5, stdin=subprocess.DEVNULL)
        return done.stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
