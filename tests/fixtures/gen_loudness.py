#!/usr/bin/env python3
"""Generate tests/fixtures/loudness_pyloudnorm.json — reference loudness values from pyloudnorm.

Run (any Python with numpy + pyloudnorm):
    python tests/fixtures/gen_loudness.py

The signals are synthetic and described by small "recipes" (sines + seeded uniform noise +
a piecewise-constant gain envelope). tests/js/loudness.test.mjs re-synthesises the same signals
from the recipes (same mulberry32 generator as studio/web/js/dsp/util.js `seededRandom`) and
compares `measureLoudness` with the values stored here. A few raw sample values and the sum of
squares of every channel are stored too, so a mismatch in the synthesis is caught as such.

Two references are stored per case:
  * integrated       — pyloudnorm's default "K-weighting" filters (its own shelf/high-pass design,
                       slightly different constants: agreement expected within 0.1 LU);
  * integratedDeMan  — pyloudnorm with filter_class="DeMan", the same analogue prototype as
                       loudness.js (agreement expected within ~0.01 LU).
"""
from __future__ import annotations

import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import pyloudnorm as pyln

OUT = Path(__file__).resolve().parent / "loudness_pyloudnorm.json"


def mulberry32(seed: int, n: int) -> np.ndarray:
    """First n outputs of util.js seededRandom(seed), as float64 in [0, 1)."""
    with np.errstate(over="ignore"):
        idx = np.arange(1, n + 1, dtype=np.uint64)
        a = ((np.uint64(seed & 0xFFFFFFFF) + idx * np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
        t = (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))) ^ t
        r = t ^ (t >> np.uint32(14))
    return r.astype(np.float64) / 4294967296.0


def synth(recipe: dict, sample_rate: int) -> np.ndarray:
    """→ float32 array (samples, channels). Mirrors synth() in tests/js/loudness.test.mjs."""
    env = recipe["envelope"]
    counts = [int(round(seg["dur"] * sample_rate)) for seg in env]
    n = sum(counts)
    gain = np.concatenate([np.full(c, seg["gain"], dtype=np.float64) for c, seg in zip(counts, env)])
    t = np.arange(n, dtype=np.float64)
    chans = []
    for comps in recipe["channels"]:
        x = np.zeros(n, dtype=np.float64)
        for comp in comps:
            if comp["type"] == "sine":
                x += comp["amp"] * np.sin((2.0 * math.pi * comp["freq"]) * t / sample_rate + comp.get("phase", 0.0))
            elif comp["type"] == "noise":
                x += comp["amp"] * (2.0 * mulberry32(comp["seed"], n) - 1.0)
            else:
                raise ValueError(comp["type"])
        chans.append((x * gain).astype(np.float32))
    return np.stack(chans, axis=1)


def sine(freq, amp, phase=0.0):
    return {"type": "sine", "freq": freq, "amp": amp, "phase": phase}


def noise(seed, amp):
    return {"type": "noise", "seed": seed, "amp": amp}


FLAT4 = [{"dur": 4.0, "gain": 1.0}]
STEPS = [
    {"dur": 2.0, "gain": 1.0},
    {"dur": 2.0, "gain": 0.03},   # ~30 dB down: removed by the relative gate
    {"dur": 1.0, "gain": 0.0},    # silence: removed by the absolute gate
    {"dur": 2.0, "gain": 0.5},
    {"dur": 1.5, "gain": 0.2},
]
MUSIC = [
    {"dur": 0.7, "gain": 0.2}, {"dur": 1.3, "gain": 0.9}, {"dur": 0.5, "gain": 0.05},
    {"dur": 1.6, "gain": 0.6}, {"dur": 0.4, "gain": 1.0}, {"dur": 1.5, "gain": 0.35},
]
CHORD_L = [sine(110, 0.25), sine(220, 0.2, 0.3), sine(329.63, 0.15, 1.1), sine(1318.5, 0.08, 2.0), noise(11, 0.05)]
CHORD_R = [sine(110, 0.25, 0.4), sine(277.18, 0.2, 0.9), sine(440, 0.12, 0.2), sine(2637, 0.06, 1.0), noise(12, 0.05)]

CASES = [
    {"name": "sine 997 Hz, both channels, amplitude 0.5, 48 kHz", "sampleRate": 48000,
     "recipe": {"channels": [[sine(997, 0.5)], [sine(997, 0.5)]], "envelope": FLAT4}},
    {"name": "sine 997 Hz, mono, full scale, 44.1 kHz", "sampleRate": 44100,
     "recipe": {"channels": [[sine(997, 1.0)]], "envelope": FLAT4}},
    {"name": "white noise, stereo, 44.1 kHz", "sampleRate": 44100,
     "recipe": {"channels": [[noise(1, 0.3)], [noise(2, 0.3)]], "envelope": [{"dur": 5.0, "gain": 1.0}]}},
    {"name": "loud / quiet / silent sections (gating), 44.1 kHz", "sampleRate": 44100,
     "recipe": {"channels": [CHORD_L, CHORD_R], "envelope": STEPS}},
    {"name": "bass heavy 60 + 110 Hz, 48 kHz", "sampleRate": 48000,
     "recipe": {"channels": [[sine(60, 0.5), sine(110, 0.3, 0.5)], [sine(80, 0.5, 1.0)]], "envelope": FLAT4}},
    {"name": "treble 6 k + 10 kHz, 44.1 kHz", "sampleRate": 44100,
     "recipe": {"channels": [[sine(6000, 0.2), sine(10000, 0.1, 0.7), noise(5, 0.02)],
                             [sine(6100, 0.2, 0.2), noise(6, 0.02)]], "envelope": FLAT4}},
    {"name": "music-like chord with level changes, 48 kHz", "sampleRate": 48000,
     "recipe": {"channels": [CHORD_L, CHORD_R], "envelope": MUSIC}},
    {"name": "music-like chord with level changes, 44.1 kHz", "sampleRate": 44100,
     "recipe": {"channels": [CHORD_L, CHORD_R], "envelope": MUSIC}},
    {"name": "music-like chord with level changes, 32 kHz", "sampleRate": 32000,
     "recipe": {"channels": [CHORD_L, CHORD_R], "envelope": MUSIC}},
    {"name": "music-like chord with level changes, 96 kHz", "sampleRate": 96000,
     "recipe": {"channels": [CHORD_L, CHORD_R], "envelope": MUSIC}},
]


def main() -> None:
    cases = []
    for case in CASES:
        sr = case["sampleRate"]
        x = synth(case["recipe"], sr)
        data = x.astype(np.float64)
        if data.shape[1] == 1:
            data = data[:, 0]
        default = pyln.Meter(sr).integrated_loudness(data)
        deman = pyln.Meter(sr, filter_class="DeMan").integrated_loudness(data)
        n = x.shape[0]
        probe = sorted({0, 1, 2, 3, n // 7, n // 3, n // 2, (2 * n) // 3, n - 2, n - 1})
        cases.append({
            **case,
            "frames": n,
            "integrated": float(default),
            "integratedDeMan": float(deman),
            "check": {
                "sumSquares": [float(np.sum(x[:, c].astype(np.float64) ** 2)) for c in range(x.shape[1])],
                "samples": [[int(i), [float(x[i, c]) for c in range(x.shape[1])]] for i in probe],
            },
        })
        print(f"{case['name']:<55} default {default:9.4f}   DeMan {deman:9.4f}")
    doc = {
        "generator": "tests/fixtures/gen_loudness.py",
        "reference": f"pyloudnorm {importlib.metadata.version('pyloudnorm')} / numpy {np.__version__}",
        "cases": cases,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
