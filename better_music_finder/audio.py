"""Read audio with ffmpeg and measure it with numpy."""

from __future__ import annotations

import io
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 44100


class AudioError(RuntimeError):
    """The audio could not be read."""


class Unreadable(AudioError):
    """ffmpeg did not accept the input."""


def _ffmpeg(arguments: list[str], data: bytes | None = None) -> bytes:
    feed = {"input": data} if data is not None else {"stdin": subprocess.DEVNULL}
    try:
        done = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *arguments],
                              capture_output=True, timeout=120, **feed)
    except FileNotFoundError:
        raise AudioError("ffmpeg is not installed") from None
    except subprocess.TimeoutExpired:
        raise AudioError("ffmpeg took too long") from None
    if done.returncode:
        reason = done.stderr.decode(errors="replace").strip().splitlines()
        raise Unreadable(reason[-1] if reason else "ffmpeg could not read the audio")
    return done.stdout


@dataclass(frozen=True)
class Clip:
    """Mono samples at RATE, and both sides when the clip is in stereo."""

    samples: np.ndarray
    left: np.ndarray | None = None
    right: np.ndarray | None = None

    @classmethod
    def from_sides(cls, both: np.ndarray) -> Clip:
        left, right = both[:, 0], both[:, 1]
        samples = (left + right) / 2
        if np.abs(left - right).max(initial=0) < 1e-4:
            return cls(samples)
        return cls(samples, left, right)

    def without_voice(self) -> np.ndarray | None:
        """What differs between the sides. Speech is nearly always in the middle,
        so it goes, and much of the music stays."""
        if self.left is None or self.right is None:
            return None
        rest = (self.left - self.right) / 2
        loud = np.sqrt((rest ** 2).mean()) > 0.04 * np.sqrt((self.samples ** 2).mean())
        return rest * min(0.9 / (np.abs(rest).max() + 1e-6), 8) if loud else None


def load_clip(path: str | Path, seconds: float = 90) -> Clip:
    return Clip.from_sides(load(path, seconds, 2).reshape(-1, 2))


def load(path: str | Path, seconds: float = 90, channels: int = 1) -> np.ndarray:
    """The first part of a file at RATE, mixed to mono unless told otherwise."""
    try:
        raw = _ffmpeg(["-i", f"file:{path}", "-map", "0:a:0", "-t", str(seconds), "-ac", str(channels),
                       "-ar", str(RATE), "-f", "f32le", "-"])
    except Unreadable:
        raise AudioError("there is no audio in that file that can be read") from None
    samples = np.frombuffer(raw, np.float32)
    if len(samples) < RATE * channels:
        raise AudioError("there is less than a second of audio")
    return samples


def change(samples: np.ndarray, pitch: float, tempo: float, rate: int = RATE) -> np.ndarray:
    """Multiply the pitch and the tempo. Equal values are a plain speed change."""
    if abs(pitch / tempo - 1) < 1e-6:
        filters = f"asetrate={RATE * pitch:.0f},aresample={rate}"
    else:
        filters = f"rubberband=pitch={pitch:.6f}:tempo={tempo:.6f},aresample={rate}"
    raw = _ffmpeg(["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-", "-af", filters,
                   "-f", "f32le", "-"], samples.astype(np.float32).tobytes())
    return np.frombuffer(raw, np.float32)


def to_wav(samples: np.ndarray, rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()


def _frames(samples: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(samples) < size:
        samples = np.pad(samples, (0, size - len(samples)))
    cut = np.lib.stride_tricks.sliding_window_view(samples, size)[::hop]
    return np.abs(np.fft.rfft(cut * np.hanning(size).astype(np.float32)))


def off_tune(samples: np.ndarray) -> tuple[float, float]:
    """How far the music sits from standard tuning, in semitones (-0.5 to 0.5).

    The second value is how clear that is, from 0 to 1. Recordings are nearly
    always in standard tuning, so a plain speed change of S leaves an offset of
    12 * log2(S), less whole semitones.
    """
    size, hop = 16384, 4096
    level = np.log(_frames(samples, size, hop) + 1e-6)
    freq = np.arange(1, level.shape[1] - 1) * RATE / size
    middle = level[:, 1:-1]
    peak = ((middle > level[:, :-2]) & (middle >= level[:, 2:]) & (freq > 110) & (freq < 2500)
            & (middle > level.max(1, keepdims=True) - 4.5))
    row, column = np.nonzero(peak)
    if not len(row):
        return 0.0, 0.0
    left, top, right = level[row, column], level[row, column + 1], level[row, column + 2]
    exact = column + 1 + 0.5 * (left - right) / (left - 2 * top + right)
    weight = np.exp(top / 2)
    weight /= np.bincount(row, weight, minlength=len(level))[row]
    turn = np.exp(2j * np.pi * 12 * np.log2(exact * RATE / size / 440))
    mean = np.sum(weight * turn) / weight.sum()
    return float(np.angle(mean) / (2 * np.pi)), float(abs(mean))
