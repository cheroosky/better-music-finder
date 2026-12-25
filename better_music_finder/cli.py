from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .audio import AudioError, load_clip
from .find import Finder, Result, edit_in_words
from .history import History
from .sources import from_link, is_link, listen, names_playing

CERTAINTY = {
    "confirmed": "Confirmed: it matches the real recording.",
    "likely": "Likely: separate lookups agree, but the recording could not be compared.",
    "words": "The sung words match, but not the recording. It may be a cover or a live version.",
    "unsure": "Not sure: only one lookup said this. Have a listen before you trust it.",
}


def in_words(result: Result) -> list[str]:
    if not result.title:
        return [result.problem or "No song found."]
    lines = [f"{result.title} by {result.artist}"]
    if edit := edit_in_words(result):
        lines.append(f"This clip: {edit}")
    if result.mixed_with:
        lines.append("Mixed with: " + "; ".join(result.mixed_with))
    if result.heard_as:
        lines.append(f"Also released as: {result.heard_as}")
    lines.append(CERTAINTY[result.certainty])
    if result.maybe:
        lines.append("Other names that came up: " + "; ".join(result.maybe))
    if result.link:
        lines.append(result.link)
    if result.problem:
        lines.append(result.problem)
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="better-music-finder",
        description="Name a song even when it is sped up, slowed or pitched.")
    parser.add_argument("source", nargs="?",
                        help="a file or a link. Leave it out to open the window")
    parser.add_argument("--listen", action="store_true", help="listen to what this computer plays")
    parser.add_argument("--mic", action="store_true", help="listen to the microphone")
    parser.add_argument("--seconds", type=float, default=15, help="how long to listen (default 15)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--history", action="store_true", help="show songs found before")
    parser.add_argument("--forget", action="store_true", help="delete the history")
    parser.add_argument("--wrong", action="store_true",
                        help="the last song was wrong: forget it")
    options = parser.parse_args(argv)
    history = History()

    if options.forget:
        history.clear()
        print("The history is deleted.")
        return 0
    if options.wrong:
        title = history.wrong()
        print(f"Forgot {title}. Try the clip again." if title else "There is nothing to forget.")
        return 0
    if options.history:
        songs = history.songs()
        if options.json:
            print(json.dumps(songs, ensure_ascii=False))
        for song in [] if options.json else songs:
            when = time.strftime("%d %b %H:%M", time.localtime(song.get("when") or 0))
            edit = f"  ({song['edit']})" if song.get("edit") else ""
            print(f"{when}  {song['title']} by {song.get('artist') or 'unknown'}{edit}")
        return 0

    if not (options.source or options.listen or options.mic):
        from .window import run

        return run()

    def say(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    names: list[str] = []
    try:
        if options.source and is_link(options.source):
            say("Opening the link")
            clip, names = from_link(options.source)
        elif options.source:
            if not Path(options.source).is_file():
                raise AudioError(f"there is no file called {options.source}")
            clip = load_clip(options.source)
        else:
            say(f"Recording for {options.seconds:.0f} s")
            clip = listen(min(max(options.seconds, 5), 30), microphone=options.mic)
            names = [] if options.mic else names_playing()
        result = Finder(say=say, history=history).find(clip, names)
    except AudioError as problem:
        print(f"Sorry, {problem}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    if options.json:
        print(json.dumps(asdict(result), ensure_ascii=False))
    else:
        print("\n" + "\n".join(in_words(result)))
    return 0 if result.title else 1
