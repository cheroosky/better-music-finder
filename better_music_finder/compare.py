"""Check a clip against a real recording at every speed and pitch.

Both become pictures of pitch against time, on a scale where a pitch change is
a plain shift. For each tempo, one 2D correlation tests all pitches and all
positions together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import RATE, _frames

BINS = 36  # per octave, so 3 per semitone
LOWEST, OCTAVES = 130.0, 5
HOP = 3072
PER_SECOND = RATE / HOP
MOST_PITCH = 8 * 3  # bins either way
LEAST_OVERLAP = 6.0  # seconds


@dataclass(frozen=True)
class Likeness:
    score: float
    speed: float  # tempo of the clip relative to the recording
    semitones: float  # pitch of the clip relative to the recording


def picture(samples: np.ndarray) -> np.ndarray:
    size = 16384
    level = np.log1p(200 * _frames(samples, size, HOP) / size)
    wanted = LOWEST * 2 ** (np.arange(BINS * OCTAVES) / BINS) * size / RATE
    low = wanted.astype(int)
    part = (wanted - low).astype(np.float32)
    image = level[:, low] * (1 - part) + level[:, low + 1] * part
    # Keep what stands out from its neighbours, not the overall tone, so that
    # bass boosts, filters and reverb matter less.
    width = 13
    padded = np.pad(image, ((0, 0), (width // 2 + 1, width // 2)), mode="edge")
    total = np.cumsum(padded, axis=1)
    image = image - (total[:, width:] - total[:, :-width]) / width
    image = np.maximum(image, 0)
    image -= image.mean(0)
    return (image / (np.linalg.norm(image, axis=1, keepdims=True) + 0.05)).astype(np.float32)


def _stretch(image: np.ndarray, factor: float) -> np.ndarray:
    count = max(2, int(len(image) * factor))
    at = np.linspace(0, len(image) - 1, count)
    low = np.minimum(at.astype(int), len(image) - 2)
    part = (at - low)[:, None].astype(np.float32)
    return image[low] * (1 - part) + image[low + 1] * part


def _best(clip: np.ndarray, recording: np.ndarray, speeds: np.ndarray) -> Likeness:
    tall = clip.shape[1] + MOST_PITCH
    best = Likeness(0.0, 1.0, 0.0)
    longest = int(len(clip) * speeds.max()) + len(recording)
    wide = -(-longest // 128) * 128  # a size that transforms quickly
    tall = -(-tall // 32) * 32
    # Pitch is transformed once; tempo only touches the time axis.
    target = np.fft.fft(np.fft.rfft(recording, tall, axis=1), wide, axis=0)
    sideways = np.fft.rfft(clip, tall, axis=1)
    energy_r = np.concatenate([[0], np.cumsum((recording ** 2).sum(1))])
    for speed in speeds:
        # A clip that plays faster has to be stretched to line up again.
        image = _stretch(clip, speed)
        energy_c = np.concatenate([[0], np.cumsum((image ** 2).sum(1))])
        turned = np.fft.fft(_stretch(sideways, speed), wide, axis=0)
        found = np.fft.irfft(np.fft.ifft(target * np.conj(turned), axis=0), tall, axis=1)
        lag = np.arange(-len(image) + 1, len(recording))
        begin, end = np.maximum(lag, 0), np.minimum(lag + len(image), len(recording))
        enough = end - begin >= min(LEAST_OVERLAP * PER_SECOND, 0.9 * len(image))
        lag, begin, end = lag[enough], begin[enough], end[enough]
        if not len(lag):
            continue
        both = np.sqrt((energy_r[end] - energy_r[begin])
                       * (energy_c[end - lag] - energy_c[begin - lag])) + 1e-6
        # Longer overlaps are better evidence than short ones.
        trust = np.sqrt(np.minimum((end - begin) / (12 * PER_SECOND), 1))
        shift = np.arange(-MOST_PITCH, MOST_PITCH + 1)
        scores = found[lag % wide][:, shift % tall] / both[:, None] * trust[:, None]
        row, column = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[row, column] > best.score:
            best = Likeness(float(scores[row, column]), float(speed), -shift[column] / 3)
    return best


def compare(clip: np.ndarray, recording: np.ndarray) -> Likeness:
    """The best fit between two pictures, and the edit that explains it."""
    rough = _best(clip, recording, np.exp(np.arange(np.log(0.6), np.log(1.7), 0.015)))
    return _best(clip, recording, rough.speed * np.exp(np.arange(-0.015, 0.0151, 0.003)))
