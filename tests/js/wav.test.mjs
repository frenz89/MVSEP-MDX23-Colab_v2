import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

import { encodeWav, decodeWav } from '../../studio/web/js/dsp/wav.js';
import { seededRandom } from '../../studio/web/js/dsp/util.js';

const fixture = JSON.parse(readFileSync(new URL('../fixtures/wav_soundfile.json', import.meta.url), 'utf8'));

function noise(n, seed, amp = 1) {
  const rand = seededRandom(seed);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = (rand() * 2 - 1) * amp;
  return x;
}

// Samples that sit exactly on the grid of a `bits`-bit integer format.
function onGrid(n, seed, bits) {
  const rand = seededRandom(seed);
  const scale = 2 ** (bits - 1);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = Math.floor((rand() * 2 - 1) * scale) / scale;
  x[0] = -1; // most negative code
  x[1] = (scale - 1) / scale; // most positive code
  x[2] = 0;
  return x;
}

// Independent quantiser: nearest integer, ties to even, clipped.
function quantise(v, bits) {
  const scale = 2 ** (bits - 1);
  const s = v * scale;
  const lo = Math.floor(s);
  const frac = s - lo;
  let r;
  if (frac < 0.5) r = lo;
  else if (frac > 0.5) r = lo + 1;
  else r = lo % 2 === 0 ? lo : lo + 1;
  return Math.max(-scale, Math.min(scale - 1, r));
}

// Raw integer codes of a PCM file produced by encodeWav (44-byte header).
function pcmCodes(buffer, bits) {
  const view = new DataView(buffer);
  const bytes = bits / 8;
  const n = (buffer.byteLength - 44 - ((buffer.byteLength - 44) % bytes)) / bytes;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = 44 + i * bytes;
    if (bits === 16) out[i] = view.getInt16(p, true);
    else if (bits === 32) out[i] = view.getInt32(p, true);
    else out[i] = view.getUint8(p) | (view.getUint8(p + 1) << 8) | (view.getInt8(p + 2) << 16);
  }
  return out;
}

const ascii = (s) => Array.from(s, (ch) => ch.charCodeAt(0));
const u16 = (v) => [v & 255, (v >> 8) & 255];
const u32 = (v) => [v & 255, (v >>> 8) & 255, (v >>> 16) & 255, (v >>> 24) & 255];
const chunk = (id, body, { pad = true, size = body.length } = {}) => [...ascii(id), ...u32(size), ...body, ...(pad && body.length % 2 ? [0] : [])];
const fmtBody = (tag, channels, sampleRate, bits) => [
  ...u16(tag), ...u16(channels), ...u32(sampleRate), ...u32((sampleRate * channels * bits) / 8), ...u16((channels * bits) / 8), ...u16(bits),
];
function riff(...chunks) {
  const body = chunks.flat();
  return Uint8Array.from([...ascii('RIFF'), ...u32(4 + body.length), ...ascii('WAVE'), ...body]).buffer;
}
const int16Bytes = (values) => values.flatMap((v) => u16(v & 0xffff));

// ------------------------------------------------------------------------------------------
// Round trips

test('round trip: 16 / 24 / 32-bit integer PCM, mono and stereo, is bit-exact for on-grid samples', () => {
  for (const bitDepth of [16, 24, 32]) {
    // float32 holds 24 significant bits: use a 24-bit grid for the 32-bit container.
    const grid = Math.min(bitDepth, 24);
    for (const channelCount of [1, 2]) {
      const channels = [];
      for (let c = 0; c < channelCount; c++) channels.push(onGrid(1001, 10 * bitDepth + c, grid));
      const wav = encodeWav(channels, 48000, { bitDepth, dither: false });
      assert.ok(wav instanceof ArrayBuffer);
      const back = decodeWav(wav);
      assert.equal(back.sampleRate, 48000);
      assert.equal(back.bitDepth, bitDepth);
      assert.equal(back.float, false);
      assert.equal(back.channels.length, channelCount);
      for (let c = 0; c < channelCount; c++) {
        assert.ok(back.channels[c] instanceof Float32Array);
        assert.deepEqual(back.channels[c], channels[c], `${bitDepth}-bit, channel ${c}`);
      }
    }
  }
});

test('round trip: 32-bit float is bit-exact for any finite value, including beyond ±1', () => {
  for (const channelCount of [1, 2]) {
    const channels = [];
    for (let c = 0; c < channelCount; c++) {
      const x = noise(777, 40 + c, 3);
      x[0] = 1.5; x[1] = -2.25; x[2] = 1e-30; x[3] = 0; x[4] = -1; x[5] = 1;
      channels.push(x);
    }
    const back = decodeWav(encodeWav(channels, 44100, { bitDepth: 32, float: true }));
    assert.equal(back.sampleRate, 44100);
    assert.equal(back.bitDepth, 32);
    assert.equal(back.float, true);
    assert.equal(back.channels.length, channelCount);
    for (let c = 0; c < channelCount; c++) assert.deepEqual(back.channels[c], channels[c]);
  }
});

test('round trip of arbitrary audio: error bounded by half an LSB for integer formats', () => {
  const left = noise(5000, 1, 0.9), right = noise(5000, 2, 0.9);
  for (const [bitDepth, lsb] of [[16, 1 / 32768], [24, 1 / 8388608], [32, 1 / 2147483648]]) {
    const back = decodeWav(encodeWav([left, right], 44100, { bitDepth, dither: false }));
    let worst = 0;
    for (let i = 0; i < left.length; i++) {
      worst = Math.max(worst, Math.abs(back.channels[0][i] - left[i]), Math.abs(back.channels[1][i] - right[i]));
    }
    // (float32 rounding of the decoded value adds a little at 24/32 bit)
    assert.ok(worst <= 0.5 * lsb + 6e-8, `${bitDepth}-bit: worst error ${worst / lsb} LSB`);
  }
});

test('stereo samples are interleaved left, right', () => {
  const left = new Float32Array([0.25, 0.5]), right = new Float32Array([-0.25, -0.5]);
  const codes = pcmCodes(encodeWav([left, right], 44100, { bitDepth: 16, dither: false }), 16);
  assert.deepEqual(codes, [8192, -8192, 16384, -16384]);
});

// ------------------------------------------------------------------------------------------
// Quantisation and dither

test('16-bit without dither is the exact rounding of x·32768 (ties to even), clipped', () => {
  const x = noise(20000, 3, 1.2); // includes values beyond ±1
  const special = [0, 1, -1, 0.5 / 32768, 1.5 / 32768, 2.5 / 32768, -0.5 / 32768, -1.5 / 32768, -2.5 / 32768,
    32766.5 / 32768, 32767 / 32768, 32767.5 / 32768, -32767.5 / 32768, 0.49 / 32768, 0.51 / 32768, 1e-9, -1e-9];
  x.set(special, 0);
  const codes = pcmCodes(encodeWav([x], 44100, { bitDepth: 16, dither: false }), 16);
  assert.equal(codes.length, x.length);
  for (let i = 0; i < x.length; i++) {
    if (codes[i] !== quantise(x[i], 16)) assert.fail(`sample ${i} (${x[i]}): got ${codes[i]}, want ${quantise(x[i], 16)}`);
  }
  // The tie cases spelled out: 0.5 → 0, 1.5 → 2, 2.5 → 2, −0.5 → 0, −1.5 → −2, −2.5 → −2.
  assert.deepEqual(codes.slice(3, 9), [0, 2, 2, 0, -2, -2]);
  assert.deepEqual(codes.slice(0, 3), [0, 32767, -32768]);
});

test('24-bit and 32-bit integer output is the exact rounding too (never dithered)', () => {
  const x = noise(5000, 4, 1.1);
  x.set([0, 1, -1, 0.5 / 8388608, 1.5 / 8388608, -0.5 / 8388608, 8388607 / 8388608], 0);
  for (const bitDepth of [24, 32]) {
    const plain = encodeWav([x], 44100, { bitDepth, dither: false });
    const codes = pcmCodes(plain, bitDepth);
    for (let i = 0; i < x.length; i++) {
      if (codes[i] !== quantise(x[i], bitDepth)) assert.fail(`${bitDepth}-bit sample ${i} (${x[i]}): got ${codes[i]}, want ${quantise(x[i], bitDepth)}`);
    }
    const withDitherFlag = encodeWav([x], 44100, { bitDepth, dither: true, seed: 5 });
    assert.deepEqual(new Uint8Array(withDitherFlag), new Uint8Array(plain), `${bitDepth}-bit ignores dither`);
  }
});

test('16-bit dither: error bounded by 1.5 LSB, deterministic for a seed, different between seeds', () => {
  const left = noise(30000, 5, 0.8), right = noise(30000, 6, 0.8);
  const a = encodeWav([left, right], 44100, { bitDepth: 16, dither: true, seed: 123 });
  const b = encodeWav([left, right], 44100, { bitDepth: 16, dither: true, seed: 123 });
  const c = encodeWav([left, right], 44100, { bitDepth: 16, dither: true, seed: 124 });
  const plain = encodeWav([left, right], 44100, { bitDepth: 16, dither: false });
  assert.deepEqual(new Uint8Array(a), new Uint8Array(b), 'same seed → identical file');
  assert.notDeepEqual(new Uint8Array(a), new Uint8Array(c), 'other seed → other noise');
  assert.notDeepEqual(new Uint8Array(a), new Uint8Array(plain), 'dither changes the samples');

  const codes = pcmCodes(a, 16);
  let worst = 0;
  for (let i = 0; i < left.length; i++) {
    worst = Math.max(worst, Math.abs(codes[2 * i] - left[i] * 32768), Math.abs(codes[2 * i + 1] - right[i] * 32768));
  }
  assert.ok(worst <= 1.5, `worst error ${worst} LSB`);
  assert.ok(worst > 0.6, 'the error exceeds plain rounding, i.e. dither is really applied');

  // Dither is on by default, with a fixed default seed (deterministic output).
  const d1 = encodeWav([left, right], 44100, { bitDepth: 16 });
  const d2 = encodeWav([left, right], 44100);
  assert.deepEqual(new Uint8Array(d1), new Uint8Array(d2));
  assert.notDeepEqual(new Uint8Array(d1), new Uint8Array(plain));
});

test('16-bit dither is TPDF: zero-mean error whose power does not depend on the signal', () => {
  const n = 120000;
  const stats = (level) => {
    const x = new Float32Array(n).fill(level / 32768);
    const codes = pcmCodes(encodeWav([x], 44100, { bitDepth: 16, seed: 99 }), 16);
    let sum = 0, sumSq = 0;
    for (let i = 0; i < n; i++) {
      const e = codes[i] - level;
      sum += e; sumSq += e * e;
    }
    return { mean: sum / n, power: sumSq / n };
  };
  // Total error power with TPDF dither of ±1 LSB is 1/4 LSB² whatever the input offset
  // (plain rounding would give 0, 0.09 and 0.25 for these three levels).
  for (const level of [100, 100.3, 100.5]) {
    const s = stats(level);
    assert.ok(Math.abs(s.mean) < 0.01, `level ${level}: mean error ${s.mean}`);
    assert.ok(Math.abs(s.power - 0.25) < 0.01, `level ${level}: error power ${s.power}`);
  }
  // Dithered silence only uses the codes −1, 0, +1; the two channels get different noise.
  const silent = [new Float32Array(4000), new Float32Array(4000)];
  const codes = pcmCodes(encodeWav(silent, 44100, { bitDepth: 16 }), 16);
  assert.ok(codes.every((v) => v >= -1 && v <= 1));
  assert.ok(codes.some((v) => v !== 0));
  let same = 0;
  for (let i = 0; i < 4000; i++) if (codes[2 * i] === codes[2 * i + 1]) same++;
  assert.ok(same < 3000, 'channels are not copies of each other');
});

test('integer formats clip values outside [−1, 1] and never wrap', () => {
  const x = new Float32Array([1, -1, 1.0001, -1.0001, 1.5, -1.5, 2, -2, 100, -100, 0.99999, Infinity, -Infinity]);
  for (const [bitDepth, max] of [[16, 32767], [24, 8388607], [32, 2147483647]]) {
    const min = -max - 1;
    const codes = pcmCodes(encodeWav([x], 44100, { bitDepth, dither: false }), bitDepth);
    assert.deepEqual(codes.slice(0, 10), [max, min, max, min, max, min, max, min, max, min], `${bitDepth}-bit`);
    assert.deepEqual(codes.slice(11), [max, min], `${bitDepth}-bit infinities`);
    const back = decodeWav(encodeWav([x], 44100, { bitDepth, dither: false })).channels[0];
    for (let i = 0; i < x.length; i++) assert.ok(Math.sign(back[i]) === Math.sign(x[i]), `${bitDepth}-bit sample ${i} kept its sign`);
  }
  // Also with dither: full-scale input stays pinned at the rails or one code inside, never flips.
  const loud = new Float32Array(5000);
  for (let i = 0; i < loud.length; i++) loud[i] = i % 2 ? 1.2 : -1.2;
  const codes = pcmCodes(encodeWav([loud], 44100, { bitDepth: 16, dither: true, seed: 3 }), 16);
  codes.forEach((v, i) => assert.equal(v, i % 2 ? 32767 : -32768));
});

test('NaN is written as silence; float output keeps finite values and tames infinities', () => {
  const x = new Float32Array([0.5, NaN, -0.5, Infinity, -Infinity, 3]);
  for (const options of [{ bitDepth: 16, dither: false }, { bitDepth: 16, dither: true }, { bitDepth: 24 }, { bitDepth: 32 }]) {
    const back = decodeWav(encodeWav([x], 44100, options)).channels[0];
    assert.ok(back.every((v) => Number.isFinite(v)), JSON.stringify(options));
    assert.ok(Math.abs(back[1]) <= 1.01 / 32768, `NaN → 0 (${JSON.stringify(options)})`);
  }
  const f = decodeWav(encodeWav([x], 44100, { bitDepth: 32, float: true })).channels[0];
  assert.deepEqual(Array.from(f), [0.5, 0, -0.5, 1, -1, 3]);
});

// ------------------------------------------------------------------------------------------
// File layout

test('16-bit file layout: canonical 44-byte header', () => {
  const frames = 10;
  const wav = encodeWav([new Float32Array(frames), new Float32Array(frames)], 44100, { bitDepth: 16, dither: false });
  assert.equal(wav.byteLength, 44 + frames * 4);
  const v = new DataView(wav);
  const tag = (o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  assert.equal(tag(0), 'RIFF');
  assert.equal(v.getUint32(4, true), wav.byteLength - 8);
  assert.equal(tag(8), 'WAVE');
  assert.equal(tag(12), 'fmt ');
  assert.equal(v.getUint32(16, true), 16);
  assert.equal(v.getUint16(20, true), 1, 'PCM');
  assert.equal(v.getUint16(22, true), 2, 'channels');
  assert.equal(v.getUint32(24, true), 44100, 'sample rate');
  assert.equal(v.getUint32(28, true), 44100 * 4, 'byte rate');
  assert.equal(v.getUint16(32, true), 4, 'block align');
  assert.equal(v.getUint16(34, true), 16, 'bits');
  assert.equal(tag(36), 'data');
  assert.equal(v.getUint32(40, true), frames * 4);
});

test('float file layout: format tag 3, 18-byte fmt chunk and a fact chunk', () => {
  const frames = 7;
  const wav = encodeWav([new Float32Array(frames)], 48000, { bitDepth: 32, float: true });
  const v = new DataView(wav);
  const tag = (o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  assert.equal(v.getUint32(4, true), wav.byteLength - 8);
  assert.equal(tag(12), 'fmt ');
  assert.equal(v.getUint32(16, true), 18);
  assert.equal(v.getUint16(20, true), 3, 'IEEE float');
  assert.equal(v.getUint16(34, true), 32);
  assert.equal(v.getUint16(36, true), 0, 'cbSize');
  assert.equal(tag(38), 'fact');
  assert.equal(v.getUint32(42, true), 4);
  assert.equal(v.getUint32(46, true), frames, 'frames in fact chunk');
  assert.equal(tag(50), 'data');
  assert.equal(v.getUint32(54, true), frames * 4);
  assert.equal(wav.byteLength, 58 + frames * 4);
});

test('odd data size (mono 24-bit, odd frame count) gets a pad byte and an even RIFF size', () => {
  const x = onGrid(5, 8, 24);
  const wav = encodeWav([x], 44100, { bitDepth: 24 });
  assert.equal(wav.byteLength, 44 + 15 + 1);
  const v = new DataView(wav);
  assert.equal(v.getUint32(40, true), 15, 'data chunk size is the real size');
  assert.equal(v.getUint32(4, true), wav.byteLength - 8);
  assert.equal(v.getUint8(wav.byteLength - 1), 0);
  assert.deepEqual(decodeWav(wav).channels[0], x);
});

test('empty audio, single samples, unequal channel lengths, bare Float32Array', () => {
  const empty = encodeWav([new Float32Array(0), new Float32Array(0)], 44100, { bitDepth: 16 });
  assert.equal(empty.byteLength, 44);
  const e = decodeWav(empty);
  assert.equal(e.channels.length, 2);
  assert.equal(e.channels[0].length, 0);

  for (const options of [{ bitDepth: 16, dither: false }, { bitDepth: 24 }, { bitDepth: 32 }, { bitDepth: 32, float: true }]) {
    const one = decodeWav(encodeWav([new Float32Array([0.5])], 22050, options));
    assert.equal(one.sampleRate, 22050);
    assert.deepEqual(Array.from(one.channels[0]), [0.5]);
  }

  // The shorter channel is completed with silence.
  for (const options of [{ bitDepth: 16, dither: false }, { bitDepth: 24 }, { bitDepth: 32, float: true }]) {
    const d = decodeWav(encodeWav([new Float32Array([0.5, 0.25, -0.5]), new Float32Array([0.125])], 44100, options));
    assert.deepEqual(Array.from(d.channels[0]), [0.5, 0.25, -0.5]);
    assert.deepEqual(Array.from(d.channels[1]), [0.125, 0, 0]);
  }
  const dithered = decodeWav(encodeWav([new Float32Array([0.5, 0.25, -0.5]), new Float32Array([0.125])], 44100, { bitDepth: 16 }));
  assert.ok(Math.abs(dithered.channels[1][2]) <= 1 / 32768);

  const mono = decodeWav(encodeWav(new Float32Array([0.25, -0.25]), 44100, { bitDepth: 16, dither: false }));
  assert.equal(mono.channels.length, 1);
  assert.deepEqual(Array.from(mono.channels[0]), [0.25, -0.25]);
});

test('encodeWav rejects invalid arguments', () => {
  const x = new Float32Array(4);
  assert.throws(() => encodeWav([], 44100), RangeError);
  assert.throws(() => encodeWav([x], 0), RangeError);
  assert.throws(() => encodeWav([x], NaN), RangeError);
  assert.throws(() => encodeWav([x], 44100, { bitDepth: 8 }), RangeError);
  assert.throws(() => encodeWav([x], 44100, { bitDepth: 20 }), RangeError);
  assert.throws(() => encodeWav([x], 44100, { bitDepth: 16, float: true }), RangeError);
  assert.throws(() => encodeWav([x], 44100, { bitDepth: 24, float: true }), RangeError);
});

// ------------------------------------------------------------------------------------------
// Decoder

test('decodeWav: WAVE_FORMAT_EXTENSIBLE (PCM and float sub-formats)', () => {
  const guidTail = [0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];
  const extensible = (subTag, channels, rate, bits) => [
    ...fmtBody(0xfffe, channels, rate, bits), ...u16(22), ...u16(bits), ...u32(3), ...u16(subTag), ...guidTail,
  ];
  const pcm = decodeWav(riff(chunk('fmt ', extensible(1, 2, 48000, 16)), chunk('data', int16Bytes([16384, -16384, 8192, -8192]))));
  assert.equal(pcm.sampleRate, 48000);
  assert.equal(pcm.bitDepth, 16);
  assert.equal(pcm.float, false);
  assert.deepEqual(pcm.channels.map((c) => Array.from(c)), [[0.5, 0.25], [-0.5, -0.25]]);

  const f32 = new Uint8Array(new Float32Array([0.75, -1.5, 0.125]).buffer);
  const flt = decodeWav(riff(chunk('fmt ', extensible(3, 1, 44100, 32)), chunk('fact', u32(3)), chunk('data', Array.from(f32))));
  assert.equal(flt.float, true);
  assert.equal(flt.bitDepth, 32);
  assert.deepEqual(Array.from(flt.channels[0]), [0.75, -1.5, 0.125]);

  // A sub-format that is neither PCM nor float is refused with a clear message.
  assert.throws(() => decodeWav(riff(chunk('fmt ', extensible(0x55, 2, 44100, 16)), chunk('data', [0, 0, 0, 0]))), /Unsupported WAV encoding/);
});

test('decodeWav: an odd-sized chunk before "data" (pad byte) and LIST chunks are skipped', () => {
  const samples = int16Bytes([1000, -1000, 2000, -2000]);
  const fmt = chunk('fmt ', fmtBody(1, 1, 44100, 16));
  const want = [1000 / 32768, -1000 / 32768, 2000 / 32768, -2000 / 32768];
  const list = chunk('LIST', [...ascii('INFO'), ...chunk('INAM', ascii('Voce\0'))]); // 5-byte name → padded
  const odd = chunk('junk', [1, 2, 3]); // 3 bytes + 1 pad byte
  assert.equal(odd.length, 8 + 4);

  for (const [name, file] of [
    ['odd chunk before data', riff(fmt, odd, chunk('data', samples))],
    ['LIST before data', riff(fmt, list, chunk('data', samples))],
    ['LIST and odd chunk before data', riff(fmt, list, odd, chunk('data', samples))],
    ['odd chunk before fmt', riff(odd, fmt, chunk('data', samples))],
    ['LIST after data', riff(fmt, chunk('data', samples), list)],
    ['id3 and bext around', riff(chunk('bext', new Array(7).fill(0)), fmt, chunk('data', samples), chunk('id3 ', [73, 68, 51]))],
  ]) {
    const d = decodeWav(file);
    assert.equal(d.sampleRate, 44100, name);
    assert.deepEqual(Array.from(d.channels[0]), want.map(Math.fround), name);
  }

  // data before fmt is unusual but legal
  const swapped = decodeWav(riff(chunk('data', samples), fmt));
  assert.deepEqual(Array.from(swapped.channels[0]), want.map(Math.fround));
});

test('decodeWav: 8-bit unsigned, 64-bit float, 3 channels', () => {
  const u8 = decodeWav(riff(chunk('fmt ', fmtBody(1, 1, 8000, 8)), chunk('data', [0, 64, 128, 192, 255])));
  assert.equal(u8.bitDepth, 8);
  assert.deepEqual(Array.from(u8.channels[0]), [-1, -0.5, 0, 0.5, 127 / 128].map(Math.fround));

  const doubles = new Uint8Array(new Float64Array([0.1, -0.7, 1.25]).buffer);
  const f64 = decodeWav(riff(chunk('fmt ', fmtBody(3, 1, 96000, 64)), chunk('data', Array.from(doubles))));
  assert.equal(f64.bitDepth, 64);
  assert.equal(f64.float, true);
  assert.equal(f64.sampleRate, 96000);
  assert.deepEqual(Array.from(f64.channels[0]), [0.1, -0.7, 1.25].map(Math.fround));

  const three = decodeWav(riff(chunk('fmt ', fmtBody(1, 3, 44100, 16)), chunk('data', int16Bytes([1, 2, 3, 4, 5, 6]))));
  assert.deepEqual(three.channels.map((c) => Array.from(c, (v) => Math.round(v * 32768))), [[1, 4], [2, 5], [3, 6]]);

  // NaN inside a float file is not passed on.
  const bad = new Uint8Array(new Float32Array([0.5, NaN, 0.25]).buffer);
  const cleaned = decodeWav(riff(chunk('fmt ', fmtBody(3, 1, 44100, 32)), chunk('data', Array.from(bad))));
  assert.deepEqual(Array.from(cleaned.channels[0]), [0.5, 0, 0.25]);
});

test('decodeWav: streamed and truncated files decode what is there', () => {
  const fmt = chunk('fmt ', fmtBody(1, 2, 44100, 16));
  const samples = int16Bytes([100, -100, 200, -200, 300, -300]);
  const want = [[100, 200, 300], [-100, -200, -300]];
  const asInts = (d) => d.channels.map((c) => Array.from(c, (v) => Math.round(v * 32768)));

  // data size 0xFFFFFFFF ("unknown", written by encoders that cannot seek back)
  assert.deepEqual(asInts(decodeWav(riff(fmt, chunk('data', samples, { size: 0xffffffff })))), want);
  // data size 0 with samples following
  assert.deepEqual(asInts(decodeWav(riff(fmt, chunk('data', samples, { size: 0 })))), want);
  // data size larger than the file (download cut short); an incomplete last frame is dropped
  const truncated = riff(fmt, chunk('data', samples.slice(0, 10), { size: 4000, pad: false }));
  assert.deepEqual(asInts(decodeWav(truncated)), [[100, 200], [-100, -200]]);
  // a really empty data chunk followed by a LIST chunk stays empty
  const emptyThenList = decodeWav(riff(fmt, chunk('data', []), chunk('LIST', [...ascii('INFO'), ...chunk('INAM', ascii('ab'))])));
  assert.equal(emptyThenList.channels[0].length, 0);
  assert.equal(emptyThenList.channels.length, 2);
});

test('decodeWav accepts ArrayBuffer, Uint8Array, Node Buffer and views with an offset', () => {
  const x = onGrid(50, 9, 16);
  const wav = encodeWav([x], 44100, { bitDepth: 16, dither: false });
  assert.deepEqual(decodeWav(wav).channels[0], x);
  assert.deepEqual(decodeWav(new Uint8Array(wav)).channels[0], x);
  assert.deepEqual(decodeWav(Buffer.from(wav)).channels[0], x);
  const shifted = new Uint8Array(wav.byteLength + 7);
  shifted.set(new Uint8Array(wav), 3);
  assert.deepEqual(decodeWav(shifted.subarray(3, 3 + wav.byteLength)).channels[0], x);
  assert.deepEqual(decodeWav(new DataView(shifted.buffer, 3, wav.byteLength)).channels[0], x);
  assert.throws(() => decodeWav('RIFF'), TypeError);
  assert.throws(() => decodeWav(null), TypeError);
});

test('decodeWav rejects what it cannot decode with a readable error', () => {
  const fmt = chunk('fmt ', fmtBody(1, 2, 44100, 16));
  const data = chunk('data', [0, 0, 0, 0]);
  assert.throws(() => decodeWav(new ArrayBuffer(0)), /Not a WAV file/);
  assert.throws(() => decodeWav(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]).buffer), /Not a WAV file/);
  assert.throws(() => decodeWav(Uint8Array.from([...ascii('fLaC'), 0, 0, 0, 34, ...new Array(40).fill(0)]).buffer), /Not a WAV file/);
  assert.throws(() => decodeWav(Uint8Array.from([...ascii('RIFF'), ...u32(4), ...ascii('AVI ')]).buffer), /Not a WAV file/);
  assert.throws(() => decodeWav(riff(data)), /no fmt chunk/);
  assert.throws(() => decodeWav(riff(fmt)), /no data chunk/);
  assert.throws(() => decodeWav(riff(chunk('fmt ', [1, 0, 2, 0]), data)), /bad fmt chunk/);
  assert.throws(() => decodeWav(riff(chunk('fmt ', fmtBody(0x55, 2, 44100, 16)), data)), /Unsupported WAV encoding \(format tag 0x55\)/);
  assert.throws(() => decodeWav(riff(chunk('fmt ', fmtBody(2, 2, 44100, 4)), data)), /Unsupported WAV encoding/);
  assert.throws(() => decodeWav(riff(chunk('fmt ', fmtBody(1, 2, 44100, 12)), data)), /Unsupported WAV sample format/);
  assert.throws(() => decodeWav(riff(chunk('fmt ', fmtBody(3, 2, 44100, 16)), data)), /Unsupported WAV sample format/);
  assert.throws(() => decodeWav(riff(chunk('fmt ', fmtBody(1, 0, 44100, 16)), data)), /zero channels/);
  assert.throws(() => decodeWav(riff(chunk('fmt ', fmtBody(1, 2, 0, 16)), data)), /sample rate 0/);
});

// ------------------------------------------------------------------------------------------
// Interoperability with libsndfile (fixture generated by tests/fixtures/gen_wav.py)

test('files written by Python soundfile decode to the samples soundfile reads back', () => {
  const names = fixture.soundfileWritten.map((c) => c.subtype);
  for (const subtype of ['PCM_16', 'PCM_24', 'FLOAT', 'PCM_32', 'PCM_U8', 'DOUBLE']) assert.ok(names.includes(subtype), subtype);
  assert.ok(fixture.soundfileWritten.some((c) => c.formatTag === 0xfffe), 'an extensible file is in the fixture');
  assert.ok(fixture.soundfileWritten.some((c) => c.chunks.includes('LIST') && c.chunks.indexOf('LIST') < c.chunks.indexOf('data')), 'a LIST-before-data file is in the fixture');

  for (const c of fixture.soundfileWritten) {
    const bytes = Buffer.from(c.wavBase64, 'base64');
    const d = decodeWav(bytes);
    assert.equal(d.sampleRate, c.sampleRate, c.name);
    assert.equal(d.channels.length, c.channels, c.name);
    assert.equal(d.float, c.subtype === 'FLOAT' || c.subtype === 'DOUBLE', c.name);
    assert.equal(d.bitDepth, { PCM_U8: 8, PCM_16: 16, PCM_24: 24, PCM_32: 32, FLOAT: 32, DOUBLE: 64 }[c.subtype], c.name);
    for (let ch = 0; ch < c.channels; ch++) {
      assert.equal(d.channels[ch].length, c.frames, c.name);
      for (let i = 0; i < c.frames; i++) {
        if (d.channels[ch][i] !== Math.fround(c.samples[ch][i])) {
          assert.fail(`${c.name}: channel ${ch} sample ${i}: decoded ${d.channels[ch][i]}, soundfile ${c.samples[ch][i]}`);
        }
      }
    }
  }
});

test('encodeWav output is byte-identical to the files soundfile verified when the fixture was generated', () => {
  const source = fixture.source.map((ch) => Float32Array.from(ch));
  assert.ok(fixture.encodeWavReadBySoundfile.length >= 9);
  const subtypes = new Set();
  for (const c of fixture.encodeWavReadBySoundfile) {
    const channels = c.channels === 1 ? [source[0]] : source;
    const wav = encodeWav(channels, fixture.sampleRate, c.options);
    assert.equal(wav.byteLength, c.bytes, c.file);
    const hash = createHash('sha256').update(Buffer.from(wav)).digest('hex');
    assert.equal(hash, c.sha256, `${c.file}: encodeWav output changed — re-run tests/fixtures/gen_wav.py to re-verify it with soundfile`);
    subtypes.add(c.subtype);
  }
  assert.deepEqual([...subtypes].sort(), ['FLOAT', 'PCM_16', 'PCM_24', 'PCM_32']);
});
