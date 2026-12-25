"""Get audio from a link or from what the computer is playing."""

from __future__ import annotations

import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .audio import AudioError, load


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


def from_link(link: str) -> tuple[np.ndarray, list[str]]:
    """The audio, and names to check. Nothing downloaded is kept."""
    import yt_dlp

    from .comments import read_hints

    with tempfile.TemporaryDirectory(prefix="name-that-edit-") as folder:
        options = {
            "format": "bestaudio/best", "outtmpl": f"{folder}/audio.%(ext)s", "quiet": True,
            "no_warnings": True, "noprogress": True, "noplaylist": True, "playlist_items": "1",
            "max_filesize": 300_000_000, "logger": _Quiet(),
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
        samples = load(files[0])
    names = names_from(info)
    if (urlsplit(link).hostname or "").endswith("tiktok.com"):
        names += read_hints(str(info.get("id") or ""), info.get("webpage_url") or link)
    return samples, names


class _Quiet:
    def debug(self, text: str) -> None: ...
    warning = error = info = debug


def listen(seconds: float = 15, microphone: bool = False) -> np.ndarray:
    """Record what the computer plays, or the microphone. The recording is deleted."""
    if not shutil.which("pw-record"):
        raise AudioError("listening needs PipeWire's pw-record")
    with tempfile.TemporaryDirectory(prefix="name-that-edit-") as folder:
        out = f"{folder}/heard.wav"
        command = ["pw-record", "--rate", "44100", "--channels", "2"]
        if not microphone:
            command += ["-P", "{ stream.capture.sink=true }"]
        process = subprocess.Popen([*command, out], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            time.sleep(seconds)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                _, errors = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                _, errors = process.communicate()
        if not Path(out).exists():
            raise AudioError(errors.decode(errors="replace").strip() or "nothing was recorded")
        samples = load(out)
    if np.abs(samples).max() < 1e-4:
        raise AudioError("it was silent. Is something playing?")
    return samples
