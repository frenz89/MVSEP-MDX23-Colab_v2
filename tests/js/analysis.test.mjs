import { test } from 'node:test';
import assert from 'node:assert/strict';

import { computePeaks, averageSpectrum, rmsDb, peakDb } from '../../studio/web/js/dsp/analysis.js';
import { FFT } from '../../studio/web/js/dsp/fft.js';
import { seededRandom } from '../../studio/web/js/dsp/util.js';

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ''}: expected ${b} ± ${tol}, got ${a}`);

function sine(sampleRate, freq, amp, seconds, phase = 0) {
  const n = Math.round(sampleRate * seconds);
  const x = new Float32Array(n);
  const w = (2 * Math.PI * freq) / sampleRate;
  for (let i = 0; i < n; i++) x[i] = amp * Math.sin(w * i + phase);
  return x;
}

function whiteNoise(n, seed, amp = 1) {
  const rand = seededRandom(seed);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = (rand() * 2 - 1) * amp;
  return x;
}

// Pink noise (power ∝ 1/f) built in the frequency domain: random phases, magnitude 1/√k.
function pinkNoise(n, seed) {
  const rand = seededRandom(seed);
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let k = 1; k < n / 2; k++) {
    const mag = 1 / Math.sqrt(k);
    const ph = 2 * Math.PI * rand();
    re[k] = mag * Math.cos(ph); im[k] = mag * Math.sin(ph);
    re[n - k] = re[k]; im[n - k] = -im[k];
  }
  new FFT(n).inverse(re, im);
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(re[i]));
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = (re[i] / peak) * 0.9;
  return x;
}

// Least-squares slope of dB against octaves over the bands between fLo and fHi.
function slopePerOctave(spec, fLo, fHi) {
  const xs = [], ys = [];
  for (let i = 0; i < spec.freqs.length; i++) {
    if (spec.freqs[i] >= fLo && spec.freqs[i] <= fHi) { xs.push(Math.log2(spec.freqs[i])); ys.push(spec.db[i]); }
  }
  const mx = xs.reduce((a, v) => a + v, 0) / xs.length;
  const my = ys.reduce((a, v) => a + v, 0) / ys.length;
  let num = 0, den = 0;
  for (let i = 0; i < xs.length; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
  return { slope: num / den, count: xs.length, mean: my, values: ys };
}

// ------------------------------------------------------------------------------------------
// computePeaks

test('computePeaks: min and max of each block of a known signal', () => {
  const x = new Float32Array([0, 0.5, -0.25, 1, /* */ -1, -0.5, -0.75, -0.125, /* */ 0.25, 0.125]);
  const p = computePeaks([x], 4);
  assert.ok(p.min instanceof Float32Array && p.max instanceof Float32Array);
  assert.deepEqual(Array.from(p.min), [-0.25, -1, 0.125]);
  assert.deepEqual(Array.from(p.max), [1, -0.125, 0.25]);
  assert.equal(p.blockSize, 4);
  assert.equal(p.length, 10);
});

test('computePeaks: over all channels (min of minima, max of maxima)', () => {
  const left = new Float32Array([0.1, 0.2, 0.3, 0.4, -0.9, 0, 0, 0]);
  const right = new Float32Array([-0.5, 0, 0, 0.35, 0.6, 0.7, -0.1, 0]);
  const p = computePeaks([left, right], 4);
  assert.deepEqual(Array.from(p.min), [-0.5, -0.9].map(Math.fround));
  assert.deepEqual(Array.from(p.max), [0.4, 0.7].map(Math.fround));
  // block size 1 on mono returns the samples themselves
  const one = computePeaks([left], 1);
  assert.deepEqual(one.min, left);
  assert.deepEqual(one.max, left);
});

test('computePeaks: sine envelope, default block size, block count', () => {
  const sr = 44100;
  const x = sine(sr, 441, 0.8, 1);
  const p = computePeaks([x, x]);
  assert.equal(p.blockSize, 256);
  assert.equal(p.max.length, Math.ceil(sr / 256));
  // every 256-sample block holds more than two periods of 441 Hz: the envelope is ±0.8
  for (let b = 0; b < p.max.length - 1; b++) {
    close(p.max[b], 0.8, 1e-3, `max of block ${b}`);
    close(p.min[b], -0.8, 1e-3, `min of block ${b}`);
  }
  // a bare Float32Array is one channel
  assert.deepEqual(computePeaks(x, 256).max, p.max);
});

test('computePeaks: edge inputs', () => {
  let p = computePeaks([], 256);
  assert.equal(p.min.length, 0);
  assert.equal(p.max.length, 0);
  p = computePeaks([new Float32Array(0)], 256);
  assert.equal(p.max.length, 0);
  p = computePeaks([new Float32Array([0.3])], 256);
  assert.deepEqual([p.min[0], p.max[0]], [Math.fround(0.3), Math.fround(0.3)]);
  p = computePeaks([new Float32Array(1000)], 100);
  assert.equal(p.max.length, 10);
  assert.ok(p.min.every((v) => v === 0) && p.max.every((v) => v === 0));
  // channels of different length: blocks beyond the shorter one only see the longer one
  p = computePeaks([new Float32Array([0.5, 0.5]), new Float32Array([0.1, 0.1, 0.2, 0.2, -0.3])], 2);
  assert.deepEqual(Array.from(p.max), [0.5, 0.2, -0.3].map(Math.fround));
  assert.deepEqual(Array.from(p.min), [0.1, 0.2, -0.3].map(Math.fround));
  // NaN samples are ignored, an all-NaN block is flat
  p = computePeaks([new Float32Array([NaN, 0.5, NaN, NaN])], 2);
  assert.deepEqual(Array.from(p.max), [0.5, 0]);
  assert.deepEqual(Array.from(p.min), [0.5, 0]);
  assert.throws(() => computePeaks([new Float32Array(4)], 0), RangeError);
  assert.throws(() => computePeaks([new Float32Array(4)], 1.5), RangeError);
});

// ------------------------------------------------------------------------------------------
// rmsDb / peakDb

test('rmsDb and peakDb: sine, square, DC, silence', () => {
  const sr = 48000;
  const tone = sine(sr, 1000, 1, 1);
  close(rmsDb([tone]), -3.0103, 1e-3, 'rms of a full-scale sine');
  close(peakDb([tone]), 0, 1e-3, 'peak of a full-scale sine');
  const half = sine(sr, 1000, 0.5, 1);
  close(rmsDb([half]), -9.0309, 1e-3, 'rms of a half-scale sine');
  close(peakDb([half]), -6.0206, 1e-3, 'peak of a half-scale sine');

  const square = new Float32Array(1000);
  for (let i = 0; i < square.length; i++) square[i] = i % 2 ? 1 : -1;
  assert.equal(rmsDb([square]), 0);
  assert.equal(peakDb([square]), 0);

  const dc = new Float32Array(100).fill(-0.5);
  close(rmsDb([dc]), -6.0206, 1e-4, 'rms of DC');
  close(peakDb([dc]), -6.0206, 1e-4, 'peak of negative DC');

  assert.equal(rmsDb([new Float32Array(100)]), -Infinity);
  assert.equal(peakDb([new Float32Array(100)]), -Infinity);
  assert.equal(rmsDb([]), -Infinity);
  assert.equal(peakDb([]), -Infinity);
  assert.equal(rmsDb([new Float32Array(0)]), -Infinity);
  assert.equal(peakDb([new Float32Array(0)]), -Infinity);
  close(rmsDb([new Float32Array([0.5])]), -6.0206, 1e-4, 'one sample');
  close(peakDb(new Float32Array([0.25])), -12.0412, 1e-4, 'bare array');
});

test('rmsDb and peakDb: several channels and sample ranges', () => {
  const loud = new Float32Array(1000).fill(1);
  const silent = new Float32Array(1000);
  // mean square over all samples of all channels: (1 + 0) / 2
  close(rmsDb([loud, silent]), -3.0103, 1e-4, 'rms over two channels');
  assert.equal(peakDb([loud, silent]), 0);
  assert.equal(peakDb([silent, loud]), 0);

  const x = new Float32Array([0, 0, 0.5, 0.5, 1, 1, 0, 0]);
  close(rmsDb([x], 2, 4), -6.0206, 1e-4, 'range rms');
  close(peakDb([x], 2, 4), -6.0206, 1e-4, 'range peak');
  assert.equal(rmsDb([x], 4, 6), 0);
  assert.equal(rmsDb([x], 6), -Infinity);
  assert.equal(peakDb([x], 0, 2), -Infinity);
  assert.equal(rmsDb([x], 5, 5), -Infinity, 'empty range');
  assert.equal(peakDb([x], 4, 100), 0, 'end beyond the signal');
});

// ------------------------------------------------------------------------------------------
// averageSpectrum

test('averageSpectrum: band layout', () => {
  const sr = 44100;
  const spec = averageSpectrum([whiteNoise(20000, 1)], sr);
  assert.ok(spec.freqs instanceof Float32Array && spec.db instanceof Float32Array);
  assert.equal(spec.freqs.length, spec.db.length);
  assert.equal(spec.freqs.length, 61, '20 Hz … 20.48 kHz in 1/6 octaves');
  close(spec.freqs[0], 20, 1e-4, 'first band');
  close(spec.freqs[6], 40, 1e-4, 'one octave up after 6 bands');
  close(spec.freqs[60], 20480, 1e-2, 'last band');
  for (let i = 1; i < spec.freqs.length; i++) close(spec.freqs[i] / spec.freqs[i - 1], 2 ** (1 / 6), 1e-5, 'geometric spacing');
  assert.ok(spec.freqs[60] * 2 ** (1 / 12) <= sr / 2, 'every band lies below Nyquist');

  const thirds = averageSpectrum([whiteNoise(20000, 1)], sr, { bandsPerOctave: 3, fMin: 25 });
  close(thirds.freqs[0], 25, 1e-4, 'fMin');
  close(thirds.freqs[3], 50, 1e-4, '3 bands per octave');
  assert.ok(thirds.freqs.length < 32);
  const at48 = averageSpectrum([whiteNoise(20000, 1)], 48000);
  assert.ok(at48.freqs.length >= spec.freqs.length);
});

test('averageSpectrum: a full-scale 1 kHz sine reads 0 dB in the band that contains 1 kHz', () => {
  for (const sr of [44100, 48000]) {
    const spec = averageSpectrum([sine(sr, 1000, 1, 2)], sr);
    let best = 0;
    for (let i = 1; i < spec.db.length; i++) if (spec.db[i] > spec.db[best]) best = i;
    const lo = spec.freqs[best] / 2 ** (1 / 12), hi = spec.freqs[best] * 2 ** (1 / 12);
    assert.ok(lo <= 1000 && 1000 < hi, `${sr}: peak band ${lo.toFixed(1)}–${hi.toFixed(1)} Hz`);
    close(spec.db[best], 0, 0.1, `${sr}: level of the peak band`);
    // Far from the tone there is (almost) nothing.
    for (let i = 0; i < spec.db.length; i++) {
      if (Math.abs(i - best) >= 4) assert.ok(spec.db[i] < -70, `${sr}: band ${spec.freqs[i].toFixed(0)} Hz reads ${spec.db[i]}`);
      assert.ok(!Number.isNaN(spec.db[i]));
    }
    // Level tracks the amplitude; identical channels read like one channel.
    const quiet = averageSpectrum([sine(sr, 1000, 0.1, 2)], sr);
    close(quiet.db[best], -20, 0.1, `${sr}: amplitude 0.1`);
    const tone = sine(sr, 1000, 1, 2);
    const stereo = averageSpectrum([tone, tone], sr);
    close(stereo.db[best], spec.db[best], 1e-4, `${sr}: stereo with equal channels`);
    // One silent channel halves the average power.
    const oneSided = averageSpectrum([tone, new Float32Array(tone.length)], sr);
    close(oneSided.db[best], spec.db[best] - 3.01, 0.01, `${sr}: one silent channel`);
  }
});

test('averageSpectrum: other tones land in their band too (low and high)', () => {
  const sr = 44100;
  for (const f of [110, 440, 3000, 9000]) {
    const spec = averageSpectrum([sine(sr, f, 0.5, 2)], sr, { fftSize: 8192 });
    let best = 0;
    for (let i = 1; i < spec.db.length; i++) if (spec.db[i] > spec.db[best]) best = i;
    const lo = spec.freqs[best] / 2 ** (1 / 12), hi = spec.freqs[best] * 2 ** (1 / 12);
    // a tone right on a band edge is shared by two bands: accept the neighbour in that case
    assert.ok(f >= lo * 0.97 && f <= hi * 1.03, `${f} Hz → band ${lo.toFixed(1)}–${hi.toFixed(1)}`);
    let total = 0;
    for (let i = 0; i < spec.db.length; i++) total += 10 ** (spec.db[i] / 10);
    close(10 * Math.log10(total), -6.02, 0.1, `${f} Hz: total power over the bands`);
  }
});

test('averageSpectrum: white noise rises 3 dB per octave, pink noise is flat', () => {
  const sr = 44100;
  const white = averageSpectrum([whiteNoise(sr * 4, 2, 0.5)], sr);
  const w = slopePerOctave(white, 100, 16000);
  assert.ok(w.count > 30);
  close(w.slope, 3.01, 0.15, 'white noise slope (dB/octave)');
  // Absolute level: uniform noise of amplitude a has power a²/3 spread evenly up to Nyquist;
  // a 1/6-octave band at f holds the fraction f·(2^(1/12) − 2^(−1/12)) / (sr/2), and the scale
  // adds 3.01 dB (sine reference).
  const i1k = white.freqs.findIndex((f) => f > 1000);
  const expected = 10 * Math.log10(2 * (0.25 / 3) * (white.freqs[i1k] * (2 ** (1 / 12) - 2 ** (-1 / 12))) / (sr / 2));
  close(white.db[i1k], expected, 0.6, 'white noise level around 1 kHz');

  const pink = averageSpectrum([pinkNoise(131072, 3)], sr);
  const p = slopePerOctave(pink, 100, 16000);
  close(p.slope, 0, 0.15, 'pink noise slope (dB/octave)');
  const spread = Math.max(...p.values) - Math.min(...p.values);
  assert.ok(spread < 2.5, `pink noise is flat within ${spread.toFixed(2)} dB`);
  // The low end (bands narrower than one FFT bin) stays smooth and on the same line.
  const lowEnd = slopePerOctave(pink, 20, 100);
  assert.ok(Math.abs(lowEnd.mean - p.mean) < 4, `low bands ${lowEnd.mean.toFixed(1)} vs ${p.mean.toFixed(1)} dB`);
});

test('averageSpectrum: silence, empty and short inputs', () => {
  const sr = 44100;
  for (const input of [[new Float32Array(10000)], [new Float32Array(0)], []]) {
    const spec = averageSpectrum(input, sr);
    assert.equal(spec.freqs.length, 61);
    assert.ok(spec.db.every((v) => v === -Infinity), 'all bands −Infinity');
  }
  // Shorter than one FFT frame: still analysed (zero-padded), level still calibrated.
  const short = averageSpectrum([sine(sr, 1000, 1, 0.05)], sr);
  let best = 0;
  for (let i = 1; i < short.db.length; i++) if (short.db[i] > short.db[best]) best = i;
  assert.ok(Math.abs(short.freqs[best] - 1000) < 120, `peak at ${short.freqs[best]}`);
  assert.ok(short.db[best] > -2 && short.db[best] < 0.2, `level ${short.db[best]}`);
  for (const n of [1, 2, 3, 100]) {
    const tiny = averageSpectrum([whiteNoise(n, 4)], sr);
    assert.ok(tiny.db.every((v) => !Number.isNaN(v)), `${n} samples: no NaN`);
  }
  const withNaN = whiteNoise(10000, 5);
  withNaN[500] = NaN;
  assert.ok(averageSpectrum([withNaN], sr).db.every((v) => !Number.isNaN(v)));
  assert.throws(() => averageSpectrum([whiteNoise(100, 1)], sr, { fftSize: 1000 }), RangeError);
  assert.throws(() => averageSpectrum([whiteNoise(100, 1)], 0), RangeError);
});

test('averageSpectrum: maxFrames thins the analysis, onProgress is throttled', () => {
  const sr = 44100;
  const x = whiteNoise(sr * 6, 6, 0.5);
  const full = averageSpectrum([x], sr);
  const thin = averageSpectrum([x], sr, { maxFrames: 40 });
  for (let i = 12; i < full.db.length; i++) close(thin.db[i], full.db[i], 1.5, `band ${full.freqs[i].toFixed(0)} Hz`);
  const seen = [];
  averageSpectrum([x, x], sr, { onProgress: (f) => seen.push(f) });
  assert.ok(seen.length >= 5 && seen.length <= 51, `${seen.length} calls`);
  for (let i = 1; i < seen.length; i++) assert.ok(seen[i] > seen[i - 1]);
  assert.equal(seen[seen.length - 1], 1);
});
