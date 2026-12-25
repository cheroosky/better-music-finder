"""Effects other than speed and pitch, measured against the real recording."""

from __future__ import annotations

import numpy as np

from .audio import RATE, _frames

EDGES = 50 * 2 ** (np.arange(0, 8.01, 0.5))  # half octaves, 50 Hz to 12.8 kHz


def tone(samples: np.ndarray) -> np.ndarray:
    """Average level of each half octave in decibels."""
    power = (_frames(samples, 8192, 8192) ** 2).mean(0)
    freq = np.arange(len(power)) * RATE / 8192
    return np.array([10 * np.log10(power[(freq >= a) & (freq < b)].mean() + 1e-9)
                     for a, b in zip(EDGES, EDGES[1:])])


def effects(clip: np.ndarray, recording: np.ndarray, semitones: float) -> list[str]:
    """`clip` and `recording` are results of tone()."""
    places = np.arange(len(clip))
    # A pitch change moves the whole tone, which is not an effect of its own.
    moved = np.interp(places - semitones / 6, places, recording)
    change = clip - moved
    change -= np.median(change[4:11])  # 200 Hz to 2 kHz
    found = []
    if change[:3].mean() > 8:
        found.append("bass boosted")
    if change[-4:-1].mean() < -14:
        found.append("muffled")
    return found


def goes_round(left: np.ndarray, right: np.ndarray) -> bool:
    """8D audio: the sound swings from ear to ear every few seconds."""
    size = RATE // 4
    count = len(left) // size
    if count < 32:
        return False
    level = [np.sqrt((side[:count * size].reshape(count, size) ** 2).mean(1)) + 1e-5
             for side in (left, right)]
    balance = 20 * np.log10(level[0] / level[1])
    balance -= balance.mean()
    if balance.std() < 2.5:
        return False
    strength = np.abs(np.fft.rfft(balance * np.hanning(count), 512)) ** 2
    period = 512 / 4 / np.maximum(np.arange(len(strength)), 1e-9)
    slow = (period >= 3) & (period <= 25)
    return strength[slow].sum() > 0.7 * strength[1:].sum()
