"""Which edits to undo first, given how far out of tune the clip is."""

from __future__ import annotations

import math
from dataclasses import dataclass

# How often each speed turns up in edits. Only the order matters.
COMMON_SPEEDS = {
    1.05: 0.3, 1.1: 0.8, 1.15: 0.8, 1.2: 1.0, 1.25: 1.0, 1.3: 0.8, 1.35: 0.4, 1.4: 0.3, 1.5: 0.2,
    0.95: 0.2, 0.9: 0.7, 0.85: 0.9, 0.8: 0.9, 0.75: 0.5, 0.7: 0.4,
}


@dataclass(frozen=True)
class Edit:
    """What was done to the song."""

    pitch: float
    tempo: float


def ranked_edits(off_tune: float) -> list[Edit]:
    """Likely edits, best first. `off_tune` is in semitones, -0.5 to 0.5."""
    scored: list[tuple[float, Edit]] = []
    # Speed changes move pitch and tempo together. The tuning offset leaves one
    # possible speed per semitone.
    for whole in range(-7, 8):
        semitones = whole + off_tune
        if not 0.5 <= abs(semitones) <= 7.2:
            continue  # smaller changes are close enough for a normal lookup
        speed = 2 ** (semitones / 12)
        weight = 0.04 + sum(
            often * math.exp(-((12 * math.log2(common) - semitones) ** 2) / (2 * 0.25**2))
            for common, often in COMMON_SPEEDS.items())
        scored.append((weight, Edit(speed, speed)))
    # Changing only one of them leaves the song in tune: apps shift the pitch
    # by whole semitones.
    in_tune = math.exp(-(off_tune**2) / (2 * 0.12**2))
    near = 2 ** (off_tune / 12)
    for tempo, often in {1.2: 0.55, 0.85: 0.5, 1.1: 0.35, 1.3: 0.35, 0.75: 0.2, 1.45: 0.1}.items():
        scored.append((often * in_tune + 0.02, Edit(near, tempo)))
    for whole, often in {2: .4, -2: .4, 3: .38, -3: .38, 1: .36, -1: .36, 4: .34, -4: .34,
                         5: .2, -5: .2}.items():
        scored.append((often * in_tune + 0.02, Edit(2 ** ((whole + off_tune) / 12), 1.0)))
    # Both changed separately, which is rarer than either alone.
    for whole in (2, -2, 3, -3, 4, -4):
        for tempo in (1.15, 0.87):
            scored.append((0.21 * in_tune + 0.015, Edit(2 ** ((whole + off_tune) / 12), tempo)))
    scored.sort(key=lambda item: -item[0])
    return [edit for _, edit in scored]
