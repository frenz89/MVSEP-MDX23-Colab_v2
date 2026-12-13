#!/usr/bin/env python3
"""Generate tests/fixtures/wav_soundfile.json — WAV interoperability with libsndfile.

Run (any Python with numpy + soundfile, and `node` on PATH):
    python tests/fixtures/gen_wav.py

Two directions are covered:

1. soundfile → decodeWav.  Small WAV files written by python-soundfile (libsndfile) in every
   sample format the decoder supports, plain and WAVE_FORMAT_EXTENSIBLE, mono and stereo, one with
   a LIST/INFO chunk in front of the audio. The file bytes are stored as base64 together with the
   samples soundfile itself reads back (float32). tests/js/wav.test.mjs decodes the bytes with
   decodeWav and requires identical samples.

2. encodeWav → soundfile.  This script runs studio/web/js/dsp/wav.js under node to encode a fixed
   source signal with every output option, reads each file with soundfile and checks format,
   length and every sample against an independent numpy quantiser. It then stores the SHA-256 of
   each verified file; the JS test re-encodes and compares the hash, so "what encodeWav writes
   today" is exactly "what soundfile was able to read here". If encodeWav's output changes on
   purpose, re-run this script.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WAV_JS = REPO / "studio" / "web" / "js" / "dsp" / "wav.js"
OUT = HERE / "wav_soundfile.json"
SAMPLE_RATE = 44100
FRAMES = 64


def source_signal() -> np.ndarray:
    """(FRAMES, 2) float32: special values first, then two sine-like sequences."""
    special = [
        0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 1e-5, -1e-5,
        32767 / 32768, 1 / 32768, 0.5 / 32768, 1.5 / 32768, -0.5 / 32768, -2.5 / 32768,
        8388607 / 8388608, 0.5 / 8388608, 0.25, -0.75, 0.999,
    ]
    x = np.zeros((FRAMES, 2), dtype=np.float64)
    for i in range(FRAMES):
        x[i, 0] = special[i] if i < len(special) else 0.9 * math.sin(2 * math.pi * (i + 1) * 3 / 17)
        j = FRAMES - 1 - i
        x[i, 1] = special[j] if j < len(special) else 0.7 * math.cos(2 * math.pi * (i + 1) * 5 / 23) * (-1) ** i
    return x.astype(np.float32)


def write_bytes(data: np.ndarray, subtype: str, fmt: str = "WAV", title: str | None = None) -> bytes:
    buf = io.BytesIO()
    with sf.SoundFile(buf, mode="w", samplerate=SAMPLE_RATE, channels=data.shape[1], subtype=subtype, format=fmt) as f:
        if title is not None:
            f.title = title
        f.write(data)
    return buf.getvalue()


def soundfile_cases(src: np.ndarray) -> list[dict]:
    inside = np.clip(src, -1.0, 32767 / 32768).astype(np.float32)  # no out-of-range values
    i16 = np.clip(np.rint(inside.astype(np.float64) * 32768), -32768, 32767).astype(np.int16)
    i32 = np.clip(np.rint(inside.astype(np.float64) * 2147483648), -2147483648, 2147483647).astype(np.int32)
    i24 = (np.clip(np.rint(inside.astype(np.float64) * 8388608), -8388608, 8388607).astype(np.int32)) << 8
    specs = [
        # name, data, subtype, container format, title
        ("PCM_16 stereo", i16, "PCM_16", "WAV", None),
        ("PCM_16 mono", i16[:, :1], "PCM_16", "WAV", None),
        ("PCM_24 stereo", i24, "PCM_24", "WAV", None),
        ("PCM_24 mono, odd data size", i24[:63, :1], "PCM_24", "WAV", None),
        ("PCM_32 stereo", i32, "PCM_32", "WAV", None),
        ("PCM_U8 stereo", i16, "PCM_U8", "WAV", None),
        ("FLOAT stereo", src, "FLOAT", "WAV", None),
        ("FLOAT mono", src[:, 1:], "FLOAT", "WAV", None),
        ("DOUBLE stereo", src.astype(np.float64) * 0.999, "DOUBLE", "WAV", None),
        ("PCM_16 stereo, WAVE_FORMAT_EXTENSIBLE", i16, "PCM_16", "WAVEX", None),
        ("PCM_24 stereo, WAVE_FORMAT_EXTENSIBLE", i24, "PCM_24", "WAVEX", None),
        ("FLOAT stereo, WAVE_FORMAT_EXTENSIBLE", src, "FLOAT", "WAVEX", None),
        ("PCM_16 stereo with LIST chunk (odd-length title)", i16, "PCM_16", "WAV", "Brano di prova"),
        ("PCM_24 mono with LIST chunk (even-length title)", i24[:, :1], "PCM_24", "WAV", "Voce"),
    ]
    cases = []
    for name, data, subtype, fmt, title in specs:
        raw = zero_peak_timestamp(write_bytes(data, subtype, fmt, title))
        back, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        info = sf.info(io.BytesIO(raw))
        assert sr == SAMPLE_RATE and back.shape == data.shape, name
        chunk_ids = list_chunks(raw)
        cases.append({
            "name": name,
            "subtype": info.subtype,
            "format": info.format,
            "sampleRate": sr,
            "channels": int(back.shape[1]),
            "frames": int(back.shape[0]),
            "chunks": chunk_ids,
            "formatTag": fmt_tag(raw),
            "wavBase64": base64.b64encode(raw).decode("ascii"),
            "samples": [[float(v) for v in back[:, c]] for c in range(back.shape[1])],
        })
        print(f"soundfile → {name:<52} {len(raw):5d} bytes  chunks {chunk_ids}")
    return cases


def zero_peak_timestamp(raw: bytes) -> bytes:
    """libsndfile stamps float files with the current time (PEAK chunk); zero it so that this
    fixture is byte-for-byte reproducible."""
    pos = 12
    out = bytearray(raw)
    while pos + 8 <= len(raw):
        size = int.from_bytes(raw[pos + 4:pos + 8], "little")
        if raw[pos:pos + 4] == b"PEAK" and size >= 8:
            out[pos + 12:pos + 16] = b"\0\0\0\0"  # body = version (4 bytes), timestamp (4 bytes), peaks
        pos += 8 + size + (size & 1)
    return bytes(out)


def list_chunks(raw: bytes) -> list[str]:
    ids, pos = [], 12
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4].decode("latin1")
        size = int.from_bytes(raw[pos + 4:pos + 8], "little")
        ids.append(cid)
        pos += 8 + size + (size & 1)
    return ids


def fmt_tag(raw: bytes) -> int:
    pos = raw.index(b"fmt ")
    return int.from_bytes(raw[pos + 8:pos + 10], "little")


NODE_SCRIPT = r"""
import { readFileSync, writeFileSync } from 'node:fs';
const [wavJs, dir] = process.argv.slice(2);
const { encodeWav } = await import(wavJs);
const job = JSON.parse(readFileSync(dir + '/job.json', 'utf8'));
const source = job.source.map((ch) => Float32Array.from(ch));
for (const c of job.cases) {
  const channels = c.channels === 1 ? [source[0]] : source;
  writeFileSync(dir + '/' + c.file, Buffer.from(encodeWav(channels, job.sampleRate, c.options)));
}
"""

ENCODE_CASES = [
    {"file": "s16_plain.wav", "channels": 2, "options": {"bitDepth": 16, "dither": False}, "subtype": "PCM_16"},
    {"file": "s16_plain_mono.wav", "channels": 1, "options": {"bitDepth": 16, "dither": False}, "subtype": "PCM_16"},
    {"file": "s16_dither_default.wav", "channels": 2, "options": {"bitDepth": 16}, "subtype": "PCM_16"},
    {"file": "s16_dither_seed7.wav", "channels": 2, "options": {"bitDepth": 16, "dither": True, "seed": 7}, "subtype": "PCM_16"},
    {"file": "s24.wav", "channels": 2, "options": {"bitDepth": 24}, "subtype": "PCM_24"},
    {"file": "s24_mono.wav", "channels": 1, "options": {"bitDepth": 24}, "subtype": "PCM_24"},
    {"file": "s32.wav", "channels": 2, "options": {"bitDepth": 32}, "subtype": "PCM_32"},
    {"file": "f32.wav", "channels": 2, "options": {"bitDepth": 32, "float": True}, "subtype": "FLOAT"},
    {"file": "f32_mono.wav", "channels": 1, "options": {"bitDepth": 32, "float": True}, "subtype": "FLOAT"},
]


def quantise(x: np.ndarray, bits: int) -> np.ndarray:
    scale = float(2 ** (bits - 1))
    return np.clip(np.rint(x.astype(np.float64) * scale), -scale, scale - 1).astype(np.int64)


def encode_checks(src: np.ndarray) -> list[dict]:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        (tmpdir / "job.json").write_text(json.dumps({
            "sampleRate": SAMPLE_RATE,
            "source": [[float(v) for v in src[:, c]] for c in range(2)],
            "cases": ENCODE_CASES,
        }))
        (tmpdir / "encode.mjs").write_text(NODE_SCRIPT)
        subprocess.run(["node", str(tmpdir / "encode.mjs"), WAV_JS.as_uri(), str(tmpdir)], check=True)
        for case in ENCODE_CASES:
            path = tmpdir / case["file"]
            raw = path.read_bytes()
            info = sf.info(str(path))
            want = src[:, : case["channels"]]
            assert info.samplerate == SAMPLE_RATE, case
            assert info.channels == case["channels"], case
            assert info.frames == FRAMES, case
            assert info.format == "WAV" and info.subtype == case["subtype"], (case, info.subtype)
            opts = case["options"]
            if opts.get("float"):
                got, _ = sf.read(str(path), dtype="float32", always_2d=True)
                assert np.array_equal(got, want), case
                detail = "samples identical to the float32 source"
            else:
                bits = opts["bitDepth"]
                got, _ = sf.read(str(path), dtype="int32", always_2d=True)
                got = got.astype(np.int64) >> (32 - bits)  # libsndfile left-justifies in int32
                exact = quantise(want, bits)
                dithered = bits == 16 and opts.get("dither", True)
                if dithered:
                    scaled = np.clip(want.astype(np.float64) * 32768.0, -32768, 32767)
                    err = np.abs(got - scaled)
                    assert err.max() <= 1.5, (case, err.max())
                    assert not np.array_equal(got, exact), case
                    detail = f"within 1.5 LSB of the source (max {err.max():.3f}), dither present"
                else:
                    assert np.array_equal(got, exact), (case, np.abs(got - exact).max())
                    detail = "samples identical to round-half-even(x·2^(bits−1)) clipped"
            results.append({
                "file": case["file"],
                "channels": case["channels"],
                "options": opts,
                "subtype": info.subtype,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "verified": detail,
            })
            print(f"encodeWav → soundfile  {case['file']:<24} {info.subtype:<7} ok: {detail}")
    return results


def main() -> None:
    src = source_signal()
    doc = {
        "generator": "tests/fixtures/gen_wav.py",
        "reference": f"python-soundfile {sf.__version__} / {sf.__libsndfile_version__} / numpy {np.__version__}",
        "sampleRate": SAMPLE_RATE,
        "source": [[float(v) for v in src[:, c]] for c in range(2)],
        "soundfileWritten": soundfile_cases(src),
        "encodeWavReadBySoundfile": encode_checks(src),
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", OUT, f"({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main())
