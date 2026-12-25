from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .audio import AudioError, load
from .find import Finder, Result, describe
from .sources import from_link, is_link, listen

CERTAINTY = {
    "confirmed": "Confirmed: it matches the real recording.",
    "likely": "Likely: separate lookups agree, but the recording could not be compared.",
    "unsure": "Not sure: only one lookup said this. Have a listen before you trust it.",
}


def in_words(result: Result) -> list[str]:
    if not result.title:
        return [result.problem or "No song found."]
    lines = [f"{result.title} by {result.artist}"]
    if result.speed is not None:
        edit = describe(result.speed, result.semitones or 0)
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
        prog="name-that-edit",
        description="Name a song even when it is sped up, slowed or pitched.")
    parser.add_argument("source", nargs="?",
                        help="a file or a link. Leave it out to open the window")
    parser.add_argument("--listen", action="store_true", help="listen to what this computer plays")
    parser.add_argument("--mic", action="store_true", help="listen to the microphone")
    parser.add_argument("--seconds", type=float, default=15, help="how long to listen (default 15)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    options = parser.parse_args(argv)

    if not (options.source or options.listen or options.mic):
        from .window import run

        return run()

    def say(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    names: list[str] = []
    try:
        if options.source and is_link(options.source):
            say("Opening the link")
            samples, names = from_link(options.source)
        elif options.source:
            if not Path(options.source).is_file():
                raise AudioError(f"there is no file called {options.source}")
            samples = load(options.source)
        else:
            say(f"Recording for {options.seconds:.0f} s")
            samples = listen(min(max(options.seconds, 5), 60), microphone=options.mic)
        result = Finder(say=say).find(samples, names)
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
