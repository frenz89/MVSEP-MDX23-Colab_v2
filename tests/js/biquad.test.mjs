import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
  biquadCoeffs, magnitudeDb, Biquad, filterChannels, filterChannelsInPlace, BIQUAD_TYPES,
  butterworthQDb, cutFilterCoeffs,
} from '../../studio/web/js/dsp/biquad.js';
import { seededRandom } from '../../studio/web/js/dsp/util.js';

const fixture = JSON.parse(readFileSync(new URL('../fixtures/biquad_webaudio.json', import.meta.url), 'utf8'));

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ''}: expected ${b} ± ${tol}, got ${a}`);

// The Web Audio specification's formulas ("Filters characteristics" of BiquadFilterNode), written
// down as in the spec: un-normalised [b0, b1, b2, a0, a1, a2].
function specCoeffs(type, f0, Q, G, Fs) {
  const A = Math.pow(10, G / 40);
  const w0 = (2 * Math.PI * f0) / Fs;
  const aQ = Math.sin(w0) / (2 * Q);
  const aQdB = Math.sin(w0) / (2 * Math.pow(10, Q / 20));
  const S = 1;
  const aS = (Math.sin(w0) / 2) * Math.sqrt((A + 1 / A) * (1 / S - 1) + 2);
  const c = Math.cos(w0);
  const sA = Math.sqrt(A);
  switch (type) {
    case 'lowpass': return [(1 - c) / 2, 1 - c, (1 - c) / 2, 1 + aQdB, -2 * c, 1 - aQdB];
    case 'highpass': return [(1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + aQdB, -2 * c, 1 - aQdB];
    case 'bandpass': return [aQ, 0, -aQ, 1 + aQ, -2 * c, 1 - aQ];
    case 'notch': return [1, -2 * c, 1, 1 + aQ, -2 * c, 1 - aQ];
    case 'allpass': return [1 - aQ, -2 * c, 1 + aQ, 1 + aQ, -2 * c, 1 - aQ];
    case 'peaking': return [1 + aQ * A, -2 * c, 1 - aQ * A, 1 + aQ / A, -2 * c, 1 - aQ / A];
    case 'lowshelf': return [
      A * ((A + 1) - (A - 1) * c + 2 * aS * sA), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - 2 * aS * sA),
      (A + 1) + (A - 1) * c + 2 * aS * sA, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - 2 * aS * sA];
    case 'highshelf': return [
      A * ((A + 1) + (A - 1) * c + 2 * aS * sA), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - 2 * aS * sA),
      (A + 1) - (A - 1) * c + 2 * aS * sA, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - 2 * aS * sA];
    default: throw new Error(type);
  }
}

const TYPES = ['lowpass', 'highpass', 'bandpass', 'notch', 'allpass', 'peaking', 'lowshelf', 'highshelf'];

// Gain (dB) of a filter measured by really filtering a sine with class Biquad.
function measuredGainDb(coeffs, freq, sampleRate) {
  const settle = sampleRate; // 1 s for the transient to die
  const n = sampleRate; // 1 s analysed: an integer number of periods for integer frequencies
  const x = new Float64Array(settle + n);
  const w = (2 * Math.PI * freq) / sampleRate;
  for (let i = 0; i < x.length; i++) x[i] = Math.sin(w * i);
  new Biquad(coeffs, 1).processChannelInPlace(x, 0);
  let re = 0, im = 0;
  for (let i = settle; i < settle + n; i++) {
    re += x[i] * Math.cos(w * i);
    im += x[i] * Math.sin(w * i);
  }
  return 20 * Math.log10((2 / n) * Math.hypot(re, im));
}

test('exports the 8 Web Audio filter types', () => {
  assert.deepEqual([...BIQUAD_TYPES], TYPES);
});

test('coefficients equal the Web Audio specification formulas for every type', () => {
  const rates = [44100, 48000, 96000];
  const freqs = [20, 80, 440, 1000, 3500, 9000, 16000, 20000];
  const qs = [-6, -3.0102999566, 0.1, 0.5, 0.7071, 1, 4, 18];
  const gains = [-24, -6, -0.5, 0, 0.5, 6, 18];
  let checked = 0;
  for (const type of TYPES) {
    for (const sr of rates) {
      for (const f of freqs) {
        for (const q of qs) {
          // bandpass/notch/allpass/peaking take a linear Q, which must be positive
          const usesLinearQ = type !== 'lowpass' && type !== 'highpass' && !type.endsWith('shelf');
          if (usesLinearQ && q <= 0) continue;
          for (const g of gains) {
            const [b0, b1, b2, a0, a1, a2] = specCoeffs(type, f, q, g, sr);
            const got = biquadCoeffs(type, f, q, g, sr);
            const label = `${type} f=${f} q=${q} g=${g} sr=${sr}`;
            close(got.b0, b0 / a0, 1e-12, `${label} b0`);
            close(got.b1, b1 / a0, 1e-12, `${label} b1`);
            close(got.b2, b2 / a0, 1e-12, `${label} b2`);
            close(got.a1, a1 / a0, 1e-12, `${label} a1`);
            close(got.a2, a2 / a0, 1e-12, `${label} a2`);
            checked++;
          }
        }
      }
    }
  }
  assert.ok(checked > 5000);
});

test('Q conventions: lowpass/highpass take Q in dB, shelves ignore Q, gain only matters for peaking/shelves', () => {
  const sr = 48000;
  // Q in dB: the gain at the cutoff frequency is exactly Q dB.
  for (const q of [-3.0103, 0, 6, 12]) {
    close(magnitudeDb(biquadCoeffs('lowpass', 1000, q, 0, sr), [1000], sr)[0], q, 1e-9, `lowpass q=${q}`);
    close(magnitudeDb(biquadCoeffs('highpass', 1000, q, 0, sr), [1000], sr)[0], q, 1e-9, `highpass q=${q}`);
  }
  for (const type of ['lowshelf', 'highshelf']) {
    assert.deepEqual(biquadCoeffs(type, 800, 0.3, 5, sr), biquadCoeffs(type, 800, 9, 5, sr), `${type} ignores Q`);
  }
  for (const type of ['lowpass', 'highpass', 'bandpass', 'notch', 'allpass']) {
    assert.deepEqual(biquadCoeffs(type, 800, 1.5, -12, sr), biquadCoeffs(type, 800, 1.5, 7, sr), `${type} ignores gain`);
  }
});

test('characteristic gains of every type', () => {
  const sr = 44100;
  const f0 = 1000;
  const near = (coeffs, f) => magnitudeDb(coeffs, [f], sr)[0];
  // lowpass: unity at DC, nothing at Nyquist
  let c = biquadCoeffs('lowpass', f0, 0, 0, sr);
  close(near(c, 0), 0, 1e-9, 'lowpass DC');
  assert.ok(near(c, sr / 2) < -200, 'lowpass Nyquist');
  // highpass: nothing at DC, unity at Nyquist
  c = biquadCoeffs('highpass', f0, 0, 0, sr);
  assert.ok(near(c, 0) < -200, 'highpass DC');
  close(near(c, sr / 2), 0, 1e-9, 'highpass Nyquist');
  // bandpass: 0 dB peak at f0, −3 dB bandwidth = f0/Q (approximately, away from Nyquist)
  c = biquadCoeffs('bandpass', f0, 4, 0, sr);
  close(near(c, f0), 0, 1e-9, 'bandpass centre');
  assert.ok(near(c, f0 * 0.5) < -9 && near(c, f0 * 2) < -9, 'bandpass skirts');
  // notch: nothing at f0, unity far away
  c = biquadCoeffs('notch', f0, 4, 0, sr);
  assert.ok(near(c, f0) < -150, 'notch centre');
  close(near(c, 0), 0, 1e-9, 'notch DC');
  close(near(c, sr / 2), 0, 1e-9, 'notch Nyquist');
  // allpass: unity everywhere
  c = biquadCoeffs('allpass', f0, 2, 0, sr);
  for (const f of [0, 50, 500, 1000, 5000, 15000, sr / 2]) close(near(c, f), 0, 1e-9, `allpass ${f}`);
  // peaking: gain at f0, unity at DC and Nyquist
  for (const g of [-12, 6]) {
    c = biquadCoeffs('peaking', f0, 1.5, g, sr);
    close(near(c, f0), g, 1e-9, 'peaking centre');
    close(near(c, 0), 0, 1e-9, 'peaking DC');
    close(near(c, sr / 2), 0, 1e-9, 'peaking Nyquist');
  }
  // shelves: full gain on their side, half the gain (in dB) at f0, unity on the other side
  for (const g of [-9, 6]) {
    c = biquadCoeffs('lowshelf', f0, 0, g, sr);
    close(near(c, 0), g, 1e-9, 'lowshelf DC');
    close(near(c, f0), g / 2, 1e-9, 'lowshelf corner');
    close(near(c, sr / 2), 0, 1e-9, 'lowshelf Nyquist');
    c = biquadCoeffs('highshelf', f0, 0, g, sr);
    close(near(c, 0), 0, 1e-9, 'highshelf DC');
    close(near(c, f0), g / 2, 1e-9, 'highshelf corner');
    close(near(c, sr / 2), g, 1e-9, 'highshelf Nyquist');
  }
});

test('matches a real browser: getFrequencyResponse of Chromium\'s BiquadFilterNode', () => {
  assert.ok(fixture.cases.length >= 60);
  for (const c of fixture.cases) {
    const coeffs = biquadCoeffs(c.type, c.freq, c.q, c.gainDb, c.sampleRate);
    const db = magnitudeDb(coeffs, fixture.freqs, c.sampleRate);
    const label = `${c.type} f=${c.freq} q=${c.q} g=${c.gainDb} sr=${c.sampleRate}`;
    c.magnitude.forEach((mag, i) => {
      if (mag > 1e-5) close(db[i], 20 * Math.log10(mag), 1e-4, `${label} @${fixture.freqs[i]} Hz`);
      else assert.ok(db[i] < -99, `${label} @${fixture.freqs[i]} Hz should be (near) silent, got ${db[i]} dB`);
    });
  }
});

test('matches a real browser: impulse response rendered by Chromium\'s BiquadFilterNode', () => {
  for (const c of fixture.cases) {
    const coeffs = biquadCoeffs(c.type, c.freq, c.q, c.gainDb, c.sampleRate);
    const x = new Float32Array(c.impulse.length);
    x[0] = 1;
    new Biquad(coeffs, 1).processInPlace([x]);
    const label = `${c.type} f=${c.freq} q=${c.q} g=${c.gainDb} sr=${c.sampleRate}${c.label ? ` (${c.label})` : ''}`;
    for (let i = 0; i < x.length; i++) close(x[i], c.impulse[i], 5e-6, `${label} sample ${i}`);
  }
});

test('degenerate parameters give the browser limits and stay finite', () => {
  const sr = 44100;
  const A2 = Math.pow(10, 6 / 20);
  const flat = (g) => ({ b0: g, b1: 0, b2: 0, a1: 0, a2: 0 });
  assert.deepEqual(biquadCoeffs('lowpass', 0, 1, 6, sr), flat(0));
  assert.deepEqual(biquadCoeffs('lowpass', 30000, 1, 6, sr), flat(1));
  assert.deepEqual(biquadCoeffs('highpass', 0, 1, 6, sr), flat(1));
  assert.deepEqual(biquadCoeffs('highpass', sr / 2, 1, 6, sr), flat(0));
  assert.deepEqual(biquadCoeffs('bandpass', 1000, 0, 6, sr), flat(1));
  assert.deepEqual(biquadCoeffs('notch', 1000, 0, 6, sr), flat(0));
  assert.deepEqual(biquadCoeffs('allpass', 1000, 0, 6, sr), flat(-1));
  close(biquadCoeffs('peaking', 1000, 0, 6, sr).b0, A2, 1e-12, 'peaking q=0');
  close(biquadCoeffs('lowshelf', sr, 0, 6, sr).b0, A2, 1e-12, 'lowshelf above Nyquist');
  close(biquadCoeffs('highshelf', 0, 0, 6, sr).b0, A2, 1e-12, 'highshelf at 0 Hz');
  for (const type of TYPES) {
    for (const [f, q, g] of [[NaN, 1, 0], [1000, NaN, 0], [1000, 1, NaN], [-5, 1, 3], [1e9, 1, 3], [1000, -4, 3], [1000, 1e6, 60], [1e-9, 1e-9, -90]]) {
      const c = biquadCoeffs(type, f, q, g, sr);
      for (const k of ['b0', 'b1', 'b2', 'a1', 'a2']) assert.ok(Number.isFinite(c[k]), `${type} f=${f} q=${q} g=${g}: ${k}=${c[k]}`);
    }
  }
  assert.throws(() => biquadCoeffs('bandstop', 1000, 1, 0, sr), RangeError);
  assert.throws(() => biquadCoeffs('lowpass', 1000, 1, 0, 0), RangeError);
});

test('peaking and shelving filters with 0 dB gain are exactly transparent', () => {
  const rand = seededRandom(5);
  const noise = new Float32Array(20000);
  for (let i = 0; i < noise.length; i++) noise[i] = rand() * 2 - 1;
  const freqs = [];
  for (let f = 10; f < 22050; f *= 1.37) freqs.push(f);
  for (const type of ['peaking', 'lowshelf', 'highshelf']) {
    for (const sr of [44100, 48000]) {
      for (const f of [31.5, 120, 500, 3000, 8000, 17000]) {
        for (const q of [0.3, 0.7, 1, 6]) {
          const c = biquadCoeffs(type, f, q, 0, sr);
          assert.equal(c.b0, 1, `${type} ${f} Hz q ${q}: b0`);
          assert.equal(c.b1, c.a1, `${type} ${f} Hz q ${q}: b1 == a1`);
          assert.equal(c.b2, c.a2, `${type} ${f} Hz q ${q}: b2 == a2`);
          const db = magnitudeDb(c, freqs, sr);
          for (let i = 0; i < db.length; i++) assert.equal(db[i], 0, `${type} ${f} Hz: response at ${freqs[i]} Hz`);
          const y = filterChannels([noise], [c])[0];
          for (let i = 0; i < noise.length; i++) {
            if (y[i] !== noise[i]) assert.fail(`${type} ${f} Hz q ${q} sr ${sr}: sample ${i} changed (${noise[i]} → ${y[i]})`);
          }
          const z = Float32Array.from(noise);
          new Biquad(c, 1).processInPlace([z]);
          assert.deepEqual(z, noise, `${type} via Biquad`);
        }
      }
    }
  }
});

test('magnitudeDb agrees with the response measured by filtering sines (±0.01 dB)', () => {
  const sr = 44100;
  const settings = {
    lowpass: [[2000, 3, 0], [300, -3.0103, 0]],
    highpass: [[150, 0, 0], [2500, 6, 0]],
    bandpass: [[1000, 2, 0], [5000, 0.7, 0]],
    notch: [[1000, 5, 0], [60, 20, 0]],
    allpass: [[800, 1, 0]],
    peaking: [[3000, 1.4, 9], [200, 4, -12]],
    lowshelf: [[120, 0, 6], [400, 0, -10]],
    highshelf: [[8000, 0, -6], [3000, 0, 8]],
  };
  const probes = [40, 97, 250, 440, 997, 1900, 3100, 6000, 9500, 15000, 19000];
  let compared = 0;
  for (const type of TYPES) {
    for (const [f, q, g] of settings[type]) {
      const coeffs = biquadCoeffs(type, f, q, g, sr);
      const predicted = magnitudeDb(coeffs, probes, sr);
      probes.forEach((probe, i) => {
        if (predicted[i] < -100) return; // deeper than the measurement can resolve
        close(measuredGainDb(coeffs, probe, sr), predicted[i], 0.01, `${type} f0=${f} q=${q} g=${g} probed at ${probe} Hz`);
        compared++;
      });
    }
  }
  assert.ok(compared > 150);
});

test('2nd-order Butterworth high-pass: −3.01 dB at the cutoff, flat above, 12 dB/octave below', () => {
  const q = 20 * Math.log10(Math.SQRT1_2);
  for (const sr of [44100, 48000]) {
    for (const fc of [40, 80, 120, 1000]) {
      const c = biquadCoeffs('highpass', fc, q, 0, sr);
      const [atFc, octaveBelow, twoOctavesBelow, threeBelow, above4, above16] = magnitudeDb(c, [fc, fc / 2, fc / 4, fc / 8, fc * 4, fc * 16], sr);
      close(atFc, -3.0103, 1e-3, `sr ${sr} fc ${fc}: gain at fc`);
      close(measuredGainDb(c, fc, sr), -3.0103, 0.01, `sr ${sr} fc ${fc}: measured gain at fc`);
      // Butterworth: |H|² = 1 / (1 + (Ωc/Ω)^4), with the bilinear frequency warping Ω = tan(π·f/sr).
      const warped = (f) => Math.tan((Math.PI * f) / sr);
      const butterworth = (f) => -10 * Math.log10(1 + Math.pow(warped(fc) / warped(f), 4));
      close(octaveBelow, butterworth(fc / 2), 1e-9, 'one octave below');
      close(above4, butterworth(fc * 4), 1e-9, 'two octaves above');
      close(octaveBelow, -10 * Math.log10(1 + 16), 0.03, 'one octave below ≈ −12.3 dB');
      close(twoOctavesBelow - threeBelow, 12.04, 0.05, 'slope 12 dB/octave');
      assert.ok(octaveBelow < atFc && twoOctavesBelow < octaveBelow);
      assert.ok(above4 > -0.02 && above4 <= 1e-9, `no peaking above the cutoff (${above4})`);
      assert.ok(above16 > -0.001 && above16 <= 1e-9);
    }
  }
  // Maximally flat: the response never exceeds 0 dB.
  const c = biquadCoeffs('highpass', 100, q, 0, 44100);
  const fs = [];
  for (let f = 5; f < 22050; f *= 1.05) fs.push(f);
  const db = magnitudeDb(c, fs, 44100);
  for (let i = 1; i < db.length; i++) {
    assert.ok(db[i] <= 1e-9, 'never above 0 dB');
    assert.ok(db[i] >= db[i - 1] - 1e-9, 'monotonic');
  }
});

test('Butterworth cut filters of 12 / 24 / 36 / 48 dB per octave', () => {
  const close3 = (a, b, msg) => close(a, b, 1e-4, msg);
  close3(butterworthQDb(12)[0], 20 * Math.log10(Math.SQRT1_2), '12 dB/oct Q');
  assert.equal(butterworthQDb(12).length, 1);
  // 4th order: Q = 1.3066 and 0.5412
  assert.equal(butterworthQDb(24).length, 2);
  close3(butterworthQDb(24)[0], 20 * Math.log10(1.3065629648763766), '24 dB/oct first Q');
  close3(butterworthQDb(24)[1], 20 * Math.log10(0.5411961001461969), '24 dB/oct second Q');
  assert.equal(butterworthQDb(36).length, 3);
  assert.equal(butterworthQDb(48).length, 4);
  for (const bad of [0, 6, 18, 20, 60, NaN]) assert.throws(() => butterworthQDb(bad), RangeError, `slope ${bad}`);
  assert.throws(() => cutFilterCoeffs('bandpass', 100, 12, 44100), RangeError);

  for (const sr of [44100, 48000]) {
    for (const type of ['highpass', 'lowpass']) {
      for (const slope of [12, 24, 36, 48]) {
        for (const fc of [80, 1000, 8000]) {
          const sections = cutFilterCoeffs(type, fc, slope, sr);
          assert.equal(sections.length, slope / 12);
          const order = slope / 6;
          const warped = (f) => Math.tan((Math.PI * f) / sr);
          // Butterworth of order n: |H|² = 1 / (1 + r^(2n)), r = Ωc/Ω (high-pass) or Ω/Ωc (low-pass).
          const ideal = (f) => {
            const r = type === 'highpass' ? warped(fc) / warped(f) : warped(f) / warped(fc);
            return -10 * Math.log10(1 + Math.pow(r, 2 * order));
          };
          const probes = [fc / 4, fc / 2, fc / 1.1, fc, fc * 1.1, fc * 2].filter((f) => f < sr / 2);
          const db = magnitudeDb(sections, probes, sr);
          probes.forEach((f, i) => close(db[i], ideal(f), 1e-8, `${type} ${slope} dB/oct fc=${fc} sr=${sr} at ${f} Hz`));
          close(magnitudeDb(sections, [fc], sr)[0], -3.0103, 1e-4, `${type} ${slope} dB/oct: −3 dB at the cutoff`);
        }
      }
    }
    // Stop-band slope of the 24 dB/octave high-pass, far below the cutoff.
    const hp24 = magnitudeDb(cutFilterCoeffs('highpass', 2000, 24, sr), [125, 250], sr);
    close(hp24[1] - hp24[0], 24.08, 0.05, 'slope 24 dB/octave');
  }

  // filterChannels with the list really applies that response.
  const sr = 44100;
  const sections = cutFilterCoeffs('highpass', 200, 24, sr);
  const n = sr * 2;
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = Math.sin((2 * Math.PI * 100 * i) / sr);
  const y = filterChannels([x], sections)[0];
  let re = 0, im = 0;
  for (let i = sr; i < n; i++) {
    re += y[i] * Math.cos((2 * Math.PI * 100 * i) / sr);
    im += y[i] * Math.sin((2 * Math.PI * 100 * i) / sr);
  }
  close(20 * Math.log10((2 / sr) * Math.hypot(re, im)), magnitudeDb(sections, [100], sr)[0], 0.01, 'measured gain one octave below');
  close(magnitudeDb(sections, [100], sr)[0], -24.1, 0.1, 'about −24 dB one octave below the cutoff');
});

test('magnitudeDb: cascades add up, typed-array frequencies, never NaN', () => {
  const sr = 48000;
  const a = biquadCoeffs('peaking', 1000, 1, 6, sr);
  const b = biquadCoeffs('highshelf', 6000, 0, -4, sr);
  const freqs = new Float32Array([30, 300, 1000, 3000, 12000]);
  const da = magnitudeDb(a, freqs, sr);
  const dbb = magnitudeDb(b, freqs, sr);
  const both = magnitudeDb([a, b], freqs, sr);
  assert.ok(both instanceof Float64Array);
  assert.equal(both.length, freqs.length);
  for (let i = 0; i < freqs.length; i++) close(both[i], da[i] + dbb[i], 1e-12, `sum at ${freqs[i]}`);
  assert.deepEqual(Array.from(magnitudeDb([], freqs, sr)), [0, 0, 0, 0, 0], 'empty cascade is flat');
  assert.equal(magnitudeDb(a, [], sr).length, 0);

  const zero = { b0: 0, b1: 0, b2: 0, a1: 0, a2: 0 };
  assert.equal(magnitudeDb(zero, [1000], sr)[0], -Infinity);
  assert.equal(magnitudeDb([zero, a], [1000], sr)[0], -Infinity);
  const notch = biquadCoeffs('notch', 12000, 3, 0, sr); // centre exactly at fs/4
  const atCentre = magnitudeDb(notch, [12000], sr)[0];
  assert.ok(atCentre < -150 && !Number.isNaN(atCentre));
  // Beyond Nyquist / negative frequencies are just the periodic response, never NaN.
  for (const v of magnitudeDb([a, b, notch], [0, -100, sr / 2, sr, 1e6], sr)) assert.ok(!Number.isNaN(v));
});

test('Biquad: streaming in blocks equals one pass; channels have independent state', () => {
  const sr = 44100;
  const coeffs = biquadCoeffs('lowpass', 900, 5, 0, sr);
  const rand = seededRandom(9);
  const n = 5000;
  const left = new Float32Array(n), right = new Float32Array(n);
  for (let i = 0; i < n; i++) { left[i] = rand() * 2 - 1; right[i] = rand() * 2 - 1; }

  const onePass = [Float32Array.from(left), Float32Array.from(right)];
  new Biquad(coeffs, 2).processInPlace(onePass);

  const blocks = [Float32Array.from(left), Float32Array.from(right)];
  const f = new Biquad(coeffs, 2);
  for (let pos = 0; pos < n;) {
    const len = Math.min(n - pos, 1 + Math.floor(rand() * 300));
    f.processInPlace(blocks, pos, pos + len);
    pos += len;
  }
  assert.deepEqual(blocks[0], onePass[0]);
  assert.deepEqual(blocks[1], onePass[1]);

  // Each channel alone gives the same result as when processed together.
  const soloR = Float32Array.from(right);
  new Biquad(coeffs, 1).processChannelInPlace(soloR, 0);
  assert.deepEqual(soloR, onePass[1]);
  let differs = false;
  for (let i = 0; i < n; i++) if (onePass[0][i] !== onePass[1][i]) differs = true;
  assert.ok(differs);

  // reset() clears the memory: a second run from reset equals the first.
  const again = Float32Array.from(left);
  f.reset();
  f.processChannelInPlace(again, 0);
  assert.deepEqual(again, onePass[0]);

  // The state slot list grows on demand.
  const g = new Biquad(coeffs, 1);
  const third = Float32Array.from(left);
  g.processChannelInPlace(third, 2);
  assert.deepEqual(third, onePass[0]);
  assert.equal(g.channelCount, 3);
});

test('Biquad: direct-form difference equation, default pass-through, setCoeffs, Float64 input', () => {
  // y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] − a1 y[n-1] − a2 y[n-2]
  const c = { b0: 0.3, b1: -0.2, b2: 0.1, a1: -0.5, a2: 0.25 };
  const x = [1, 0.5, -0.25, 0.75, 0, 0, -1, 0.3];
  const want = [];
  for (let n = 0; n < x.length; n++) {
    want[n] = c.b0 * x[n] + c.b1 * (x[n - 1] || 0) + c.b2 * (x[n - 2] || 0) - c.a1 * (want[n - 1] || 0) - c.a2 * (want[n - 2] || 0);
  }
  const y = Float64Array.from(x);
  new Biquad(c, 1).processInPlace(y);
  for (let n = 0; n < x.length; n++) close(y[n], want[n], 1e-15, `sample ${n}`);

  const same = Float32Array.from(x);
  const f = new Biquad();
  f.processInPlace([same]);
  assert.deepEqual(Array.from(same), Array.from(Float32Array.from(x)), 'default is a pass-through');

  assert.equal(f.setCoeffs({ b0: 0.5, b1: 0, b2: 0, a1: 0, a2: 0 }), f);
  f.processInPlace([same]);
  assert.deepEqual(Array.from(same), Array.from(Float32Array.from(x.map((v) => v * 0.5))));
});

test('Biquad: silence, empty and 1-sample input, and recovery from NaN', () => {
  const c = biquadCoeffs('peaking', 1000, 2, 12, 44100);
  const f = new Biquad(c, 2);
  const silent = [new Float32Array(1000), new Float32Array(1000)];
  f.processInPlace(silent);
  assert.ok(silent[0].every((v) => v === 0) && silent[1].every((v) => v === 0));
  f.processInPlace([new Float32Array(0), new Float32Array(0)]);
  const one = [new Float32Array([0.5])];
  new Biquad(c, 1).processInPlace(one);
  close(one[0][0], 0.5 * c.b0, 1e-7, 'first output sample is b0·x');

  // Non-finite samples count as silence: no NaN comes out, and the filter state stays usable.
  const bad = new Float32Array([0.1, NaN, 0.2, Infinity, 0.3, -Infinity, 0.25]);
  const zeroed = new Float32Array([0.1, 0, 0.2, 0, 0.3, 0, 0.25]);
  f.reset();
  f.processChannelInPlace(bad, 0);
  const g = new Biquad(c, 1);
  g.processChannelInPlace(zeroed, 0);
  assert.deepEqual(bad, zeroed, 'NaN/Infinity are treated as 0');
  const after = new Float32Array([0.25, -0.25, 0.5]);
  const clean = Float32Array.from(after);
  f.processChannelInPlace(after, 0);
  g.processChannelInPlace(clean, 0);
  assert.deepEqual(after, clean, 'and the following block continues normally');
});

test('Biquad and filterChannels refuse coefficients that are not five finite numbers', () => {
  const good = biquadCoeffs('lowpass', 1000, 0, 0, 44100);
  for (const bad of [null, 2, {}, { ...good, a2: NaN }, { ...good, b0: Infinity }, { ...good, b1: undefined }, { ...good, a1: '0.5' }]) {
    assert.throws(() => new Biquad(bad, 1), TypeError);
    assert.throws(() => new Biquad(good, 1).setCoeffs(bad), TypeError);
    assert.throws(() => filterChannels([new Float32Array(4)], [good, bad]), TypeError);
    assert.throws(() => filterChannelsInPlace([new Float32Array(4)], bad), TypeError);
  }
});

test('filterChannels: new arrays, input untouched, cascade equals sections applied in order', () => {
  const sr = 48000;
  const rand = seededRandom(21);
  const n = 30000; // several internal blocks
  const left = new Float32Array(n), right = new Float32Array(n);
  for (let i = 0; i < n; i++) { left[i] = rand() * 2 - 1; right[i] = (rand() * 2 - 1) * 0.3; }
  const leftCopy = Float32Array.from(left);
  const sections = [
    biquadCoeffs('highpass', 80, -3.0103, 0, sr),
    biquadCoeffs('peaking', 2500, 1.2, 5, sr),
    biquadCoeffs('highshelf', 9000, 0, -3, sr),
  ];
  const out = filterChannels([left, right], sections);
  assert.equal(out.length, 2);
  assert.ok(out[0] instanceof Float32Array && out[0] !== left && out[0].length === n);
  assert.deepEqual(left, leftCopy, 'input not modified');

  // Reference: the same cascade in Float64, sample by sample.
  for (const [ch, x] of [[0, left], [1, right]]) {
    const ref = Float64Array.from(x);
    for (const s of sections) new Biquad(s, 1).processChannelInPlace(ref, 0);
    let worst = 0;
    for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(out[ch][i] - ref[i]));
    assert.ok(worst < 2e-7, `channel ${ch}: max deviation ${worst}`);
  }

  // A single coefficient set is accepted as a one-section cascade.
  const single = filterChannels([left], sections[1])[0];
  const viaList = filterChannels([left], [sections[1]])[0];
  assert.deepEqual(single, viaList);

  // The in-place variant gives the same samples in the given arrays.
  const inPlace = [Float32Array.from(left), Float32Array.from(right)];
  const returned = filterChannelsInPlace(inPlace, sections);
  assert.equal(returned, inPlace);
  assert.deepEqual(inPlace[0], out[0]);
  assert.deepEqual(inPlace[1], out[1]);
});

test('filterChannels: edge inputs', () => {
  const c = biquadCoeffs('lowpass', 1000, 0, 0, 44100);
  assert.deepEqual(filterChannels([], [c]), []);
  const empty = filterChannels([new Float32Array(0)], [c]);
  assert.equal(empty.length, 1);
  assert.equal(empty[0].length, 0);
  const one = filterChannels([new Float32Array([1])], [c])[0];
  close(one[0], c.b0, 1e-9, 'one sample');
  const x = new Float32Array([0.1, -0.2, 0.3]);
  const copy = filterChannels([x], [])[0];
  assert.notEqual(copy, x);
  assert.deepEqual(copy, x, 'no sections = copy');
  const silent = filterChannels([new Float32Array(500)], [c, c])[0];
  assert.ok(silent.every((v) => v === 0));
  const withNaN = filterChannels([new Float32Array([0.5, NaN, 0.5, 0.5])], [c])[0];
  assert.ok(withNaN.every((v) => !Number.isNaN(v)), 'never returns NaN');
});
