"""Songs found before: a list for people, and recordings to compare first."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

KEPT = 40  # recordings


def _home(variable: str, fallback: str) -> Path:
    return Path(os.environ.get(variable) or Path.home() / fallback) / "better-music-finder"


class History:
    def __init__(self, listed: Path | None = None, recordings: Path | None = None) -> None:
        self.file = listed or _home("XDG_STATE_HOME", ".local/state") / "history.jsonl"
        self.recordings = recordings or _home("XDG_CACHE_HOME", ".cache") / "recordings"

    def add(self, song: dict) -> None:
        kept = {k: song.get(k) for k in ("title", "artist", "link", "artwork", "certainty", "edit")}
        last = next(iter(self.songs(1)), {})
        if all(last.get(key) == value for key, value in kept.items()):
            return  # the same clip again
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            whole = not self.file.exists() or self.file.read_bytes()[-1:] in (b"", b"\n")
            with open(self.file, "a", encoding="utf-8",
                      opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
                # A line that was cut off must not swallow this one.
                start = "" if whole else "\n"
                file.write(start + json.dumps({"when": int(time.time()), **kept},
                                              ensure_ascii=False) + "\n")
        except OSError:
            pass

    def songs(self, most: int = 100) -> list[dict]:
        """Newest first."""
        try:
            lines = self.file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        found = []
        for line in reversed(lines):
            try:
                song = json.loads(line)
            except ValueError:
                continue  # a half written line
            if isinstance(song, dict) and song.get("title"):
                found.append(song)
            if len(found) == most:
                break
        return found

    def clear(self) -> None:
        self.file.unlink(missing_ok=True)
        for file in self.recordings.glob("*.npz"):
            file.unlink(missing_ok=True)

    def wrong(self) -> str:
        """Forget the newest song, so that it is not recognised again. Returns its title."""
        song = next(iter(self.songs(1)), None)
        if not song:
            return ""
        same = (song["title"], song.get("artist"))
        kept = [one for one in reversed(self.songs(10**9)) if (one["title"], one.get("artist")) != same]
        part = self.file.with_suffix(".part")
        with open(part, "w", encoding="utf-8",
                  opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
            file.writelines(json.dumps(one, ensure_ascii=False) + "\n" for one in kept)
        part.replace(self.file)
        self._recording(*same).unlink(missing_ok=True)
        return song["title"]

    def _recording(self, title: str, artist: str | None) -> Path:
        name = hashlib.sha256(f"{title}\n{artist}".encode()).hexdigest()[:24]
        return self.recordings / f"{name}.npz"

    def remember(self, song: dict, picture: np.ndarray, tone: np.ndarray) -> None:
        try:
            self.recordings.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self._recording(song["title"], song["artist"]), picture=picture.astype(np.float16), tone=tone,
                                song=json.dumps(song))
            files = sorted(self.recordings.glob("*.npz"), key=lambda f: f.stat().st_mtime)
            for file in files[:-KEPT]:
                file.unlink(missing_ok=True)
        except OSError:
            pass

    def known(self) -> list[tuple[dict, np.ndarray, np.ndarray]]:
        found = []
        for file in self.recordings.glob("*.npz"):
            try:
                with np.load(file, allow_pickle=False) as data:
                    found.append((json.loads(str(data["song"])), data["picture"].astype(np.float32),
                                  data["tone"]))
            except (OSError, ValueError, KeyError, EOFError):
                continue
        return found
