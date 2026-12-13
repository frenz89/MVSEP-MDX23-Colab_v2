import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
  kWeightingCoeffs, LoudnessMeter, measureLoudness, truePeakDb, samplePeakDb,
  TruePeakMeter, TRUE_PEAK_PHASES, TRUE_PEAK_LATENCY,
} from '../../studio/web/js/dsp/loudness.js';
import { magnitudeDb, filterChannels } from '../../studio/web/js/dsp/biquad.js';
import { seededRandom } from '../../studio/web/js/dsp/util.js';

const pyln = JSON.parse(readFileSync(new URL('../fixtures/loudness_pyloudnorm.json', import.meta.url), 'utf8'));

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ''}: expected ${b} ± ${tol}, got ${a}`);

function sine(sampleRate, freq, amp, seconds, phase = 0) {
  const n = Math.round(sampleRate * seconds);
  const x = new Float32Array(n);
  const w = (2 * Math.PI * freq) / sampleRate;
  for (let i = 0; i < n; i++) x[i] = amp * Math.sin(w * i + phase);
  return x;
}

function noise(n, seed, amp = 1) {
  const rand = seededRandom(seed);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = (rand() * 2 - 1) * amp;
  return x;
}

function concat(...parts) {
  const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// Raised-cosine fade in/out so a test tone has no abrupt edges.
function faded(x, fadeSamples) {
  const y = Float32Array.from(x);
  for (let i = 0; i < fadeSamples; i++) {
    const g = 0.5 - 0.5 * Math.cos((Math.PI * i) / fadeSamples);
    y[i] *= g;
    y[y.length - 1 - i] *= g;
  }
  return y;
}

// BS.1770-4 integrated loudness straight from the text of the recommendation: K-weight, mean
// square of every 400 ms block (75 % overlap), absolute gate at −70 LKFS, relative gate 10 LU
// under the mean of the blocks that passed the absolute gate.
function referenceIntegrated(channels, sampleRate) {
  const y = filterChannels(channels, kWeightingCoeffs(sampleRate));
  const block = Math.round(0.4 * sampleRate);
  const step = Math.round(0.1 * sampleRate);
  const z = [];
  for (let start = 0; start + block <= y[0].length; start += step) {
    let sum = 0;
    for (const ch of y) {
      let s = 0;
      for (let i = start; i < start + block; i++) s += ch[i] * ch[i];
      sum += s / block;
    }
    z.push(sum);
  }
  const loud = (e) => -0.691 + 10 * Math.log10(e);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const absGated = z.filter((e) => loud(e) > -70);
  if (absGated.length === 0) return -Infinity;
  const relThreshold = loud(mean(absGated)) - 10;
  const gated = absGated.filter((e) => loud(e) > relThreshold);
  return loud(mean(gated));
}

// ------------------------------------------------------------------------------------------
// K-weighting

test('K-weighting at 48 kHz equals the ITU-R BS.1770 coefficient table', () => {
  const [shelf, highpass] = kWeightingCoeffs(48000);
  // Table 1 (pre-filter) and Table 2 (RLB filter) of the recommendation.
  close(shelf.b0, 1.53512485958697, 1e-9, 'pre-filter b0');
  close(shelf.b1, -2.69169618940638, 1e-9, 'pre-filter b1');
  close(shelf.b2, 1.19839281085285, 1e-9, 'pre-filter b2');
  close(shelf.a1, -1.69065929318241, 1e-9, 'pre-filter a1');
  close(shelf.a2, 0.73248077421585, 1e-9, 'pre-filter a2');
  assert.equal(highpass.b0, 1, 'RLB b0');
  assert.equal(highpass.b1, -2, 'RLB b1');
  assert.equal(highpass.b2, 1, 'RLB b2');
  close(highpass.a1, -1.99004745483398, 1e-9, 'RLB a1');
  close(highpass.a2, 0.99007225036621, 1e-9, 'RLB a2');
});

test('K-weighting at 44.1 kHz equals the published coefficients for that rate', () => {
  // Values commonly quoted for 44.1 kHz (same analogue prototype, bilinear transform).
  const [shelf, highpass] = kWeightingCoeffs(44100);
  close(shelf.b0, 1.5308412300498355, 1e-9, 'b0');
  close(shelf.b1, -2.6509799951536985, 1e-9, 'b1');
  close(shelf.b2, 1.1690790799210682, 1e-9, 'b2');
  close(shelf.a1, -1.6636551132560204, 1e-9, 'a1');
  close(shelf.a2, 0.7125954280732254, 1e-9, 'a2');
  close(highpass.a1, -1.9891696736297957, 1e-9, 'RLB a1');
  close(highpass.a2, 0.9891990357870394, 1e-9, 'RLB a2');
  // The numerator keeps the shape [1, −2, 1]; its scale keeps the 48 kHz pass-band gain.
  assert.equal(highpass.b1, -2 * highpass.b0);
  assert.equal(highpass.b2, highpass.b0);
  close(highpass.b0, 1, 1e-3, 'RLB b0 ≈ 1');
});

test('K-weighting has the same frequency response at every sample rate', () => {
  const freqs = [20, 38, 60, 100, 200, 500, 997, 2000, 4000, 8000, 10000];
  const at48 = magnitudeDb(kWeightingCoeffs(48000), freqs, 48000);
  // Shape of the curve: +0.691 dB at 997 Hz (hence the −0.691 in the loudness formula),
  // +4 dB shelf at the top, −6 dB around 38 Hz.
  close(at48[6], 0.691, 0.001, 'gain at 997 Hz');
  close(at48[10], 4.0, 0.05, 'gain at 10 kHz');
  close(at48[1], -6.0, 0.05, 'gain at 38 Hz');
  assert.ok(at48[0] < -13);
  for (const sr of [32000, 44100, 88200, 96000, 192000]) {
    const r = magnitudeDb(kWeightingCoeffs(sr), freqs, sr);
    freqs.forEach((f, i) => close(r[i], at48[i], 0.01, `${sr} Hz vs 48 kHz at ${f} Hz`));
  }
  assert.throws(() => kWeightingCoeffs(0), RangeError);
  assert.throws(() => kWeightingCoeffs(NaN), RangeError);
});

// ------------------------------------------------------------------------------------------
// Integrated loudness

test('ITU reference: a 0 dBFS 997 Hz sine reads −3.01 LUFS in one channel, 0.00 in both', () => {
  for (const sr of [44100, 48000, 96000]) {
    const tone = sine(sr, 997, 1, 5);
    const silent = new Float32Array(tone.length);
    const both = measureLoudness([tone, tone], sr);
    close(both.integrated, 0, 0.05, `${sr} Hz both channels`);
    close(both.integrated, 0, 0.005, `${sr} Hz both channels (tight)`);
    close(measureLoudness([tone, silent], sr).integrated, -3.01, 0.05, `${sr} Hz left only`);
    close(measureLoudness([silent, tone], sr).integrated, -3.01, 0.05, `${sr} Hz right only`);
    close(measureLoudness([tone], sr).integrated, -3.01, 0.05, `${sr} Hz mono`);
    close(measureLoudness(tone, sr).integrated, -3.01, 0.05, `${sr} Hz bare Float32Array`);
  }
});

test('EBU Tech 3341 style levels: −23 and −33 dBFS stereo sines read −23.0 and −33.0 LUFS', () => {
  for (const sr of [44100, 48000]) {
    for (const level of [-23, -33, -40]) {
      const tone = sine(sr, 1000, Math.pow(10, level / 20), 4);
      close(measureLoudness([tone, tone], sr).integrated, level, 0.1, `${sr} Hz ${level} dBFS`);
    }
  }
});

test('relative gate: loud part then quiet part (expected value worked out by hand)', () => {
  // 5 s at level A then 5 s 20 dB lower, same sine in both channels.
  // Gating blocks are 400 ms long and start every 100 ms: block j covers [0.1·j, 0.1·j + 0.4] s.
  //   j = 0…46  (47 blocks) lie in the loud part            → power 1 (relative to the loud level)
  //   j = 47,48,49 straddle the change with 75/50/25 % loud → 0.7525, 0.505, 0.2575
  //   j = 50…96 (47 blocks) lie in the quiet part           → power 0.01
  // All are above −70 LUFS. Mean of all 97 = 0.505 → relative threshold = 0.0505 (−10 LU):
  // the quiet blocks (0.01) are gated out, the three transition blocks stay.
  // Gated mean = (47 + 0.7525 + 0.505 + 0.2575) / 50 = 0.9703 → 10·log10 = −0.131 LU.
  const expectedOffset = 10 * Math.log10((47 + 0.7525 + 0.505 + 0.2575) / 50);
  close(expectedOffset, -0.131, 0.001, 'hand calculation');
  for (const sr of [44100, 48000]) {
    const amp = Math.pow(10, -20 / 20);
    const x = concat(sine(sr, 997, amp, 5), sine(sr, 997, amp * 0.1, 5));
    const got = measureLoudness([x, x], sr).integrated;
    close(got, -20 + expectedOffset, 0.02, `${sr} Hz gated loudness`);
    // Without the relative gate the answer would be 10·log10(0.505) = −2.97 LU: clearly different.
    assert.ok(Math.abs(got - (-20 + 10 * Math.log10(0.505))) > 2.5);
    close(got, referenceIntegrated([x, x], sr), 0.001, `${sr} Hz vs reference implementation`);
  }
});

test('absolute gate: blocks under −70 LUFS are ignored, also when computing the relative threshold', () => {
  const sr = 48000;
  // 3 s at −20 LUFS followed by 7 s at −80 LUFS (below the absolute gate).
  // Blocks j = 0…26 are loud, j = 27,28,29 are 75/50/25 % loud, the rest (−80) is dropped by the
  // absolute gate: integrated = −20 + 10·log10((27 + 0.75 + 0.5 + 0.25) / 30) = −20 − 0.223.
  const amp = Math.pow(10, -20 / 20);
  const x = concat(sine(sr, 997, amp, 3), sine(sr, 997, amp * 1e-3, 7));
  const got = measureLoudness([x, x], sr).integrated;
  close(got, -20 + 10 * Math.log10(28.5 / 30), 0.02, 'gated loudness');
  close(got, referenceIntegrated([x, x], sr), 0.001, 'vs reference implementation');

  // A whole programme under the absolute gate has no loudness at all …
  const faint = sine(sr, 997, Math.pow(10, -72 / 20), 3);
  assert.equal(measureLoudness([faint, faint], sr).integrated, -Infinity);
  // … and just above it, it has.
  const audible = sine(sr, 997, Math.pow(10, -68 / 20), 3);
  close(measureLoudness([audible, audible], sr).integrated, -68, 0.05, '−68 dBFS tone');
});

test('gating on noise with several levels and silences agrees with the reference implementation', () => {
  for (const [sr, seed] of [[44100, 1], [48000, 2]]) {
    const sec = (s) => Math.round(s * sr);
    const mk = (s, amp, sd) => noise(sec(s), sd, amp);
    const left = concat(mk(1.3, 0.5, seed), mk(2.2, 0.01, seed + 10), new Float32Array(sec(1.1)), mk(0.9, 0.2, seed + 20), mk(2.6, 0.003, seed + 30), mk(1.2, 0.7, seed + 40));
    const right = concat(mk(1.3, 0.4, seed + 1), mk(2.2, 0.02, seed + 11), new Float32Array(sec(1.1)), mk(0.9, 0.25, seed + 21), mk(2.6, 0.002, seed + 31), mk(1.2, 0.6, seed + 41));
    const got = measureLoudness([left, right], sr).integrated;
    const want = referenceIntegrated([left, right], sr);
    assert.ok(Number.isFinite(want));
    close(got, want, 0.001, `${sr} Hz`);
  }
});

test('agrees with pyloudnorm on the fixture signals (within 0.1 LU)', () => {
  assert.ok(pyln.cases.length >= 8);
  for (const c of pyln.cases) {
    const channels = synthFromRecipe(c.recipe, c.sampleRate);
    assert.equal(channels[0].length, c.frames, `${c.name}: length`);
    // The signal must be the one Python measured: a few samples and the energy of each channel.
    for (const [index, values] of c.check.samples) {
      values.forEach((v, ch) => close(channels[ch][index], v, 2e-6, `${c.name}: sample ${index} of channel ${ch}`));
    }
    channels.forEach((x, ch) => {
      let s = 0;
      for (let i = 0; i < x.length; i++) s += x[i] * x[i];
      close(s / c.check.sumSquares[ch], 1, 1e-6, `${c.name}: energy of channel ${ch}`);
    });

    const got = measureLoudness(channels, c.sampleRate).integrated;
    // pyloudnorm's default filters use slightly different constants (its high-pass has unity
    // pass-band gain, the ITU one +0.043 dB): 0.1 LU is the agreed tolerance.
    close(got, c.integrated, 0.1, `${c.name} vs pyloudnorm (default filters)`);
    // Same analogue prototype as loudness.js: much closer. The small rest away from 48 kHz is
    // the pass-band gain of the high-pass, which pyloudnorm/libebur128 let drift with the rate.
    close(got, c.integratedDeMan, c.sampleRate === 48000 ? 0.001 : 0.03, `${c.name} vs pyloudnorm (DeMan filters)`);
  }
});

function synthFromRecipe(recipe, sampleRate) {
  const counts = recipe.envelope.map((seg) => Math.round(seg.dur * sampleRate));
  const n = counts.reduce((a, b) => a + b, 0);
  const gain = new Float64Array(n);
  let pos = 0;
  recipe.envelope.forEach((seg, i) => { gain.fill(seg.gain, pos, pos + counts[i]); pos += counts[i]; });
  return recipe.channels.map((components) => {
    const x = new Float64Array(n);
    for (const comp of components) {
      if (comp.type === 'sine') {
        const w = 2.0 * Math.PI * comp.freq;
        const phase = comp.phase || 0;
        for (let i = 0; i < n; i++) x[i] += comp.amp * Math.sin((w * i) / sampleRate + phase);
      } else if (comp.type === 'noise') {
        const rand = seededRandom(comp.seed);
        for (let i = 0; i < n; i++) x[i] += comp.amp * (2.0 * rand() - 1.0);
      } else {
        throw new Error(`unknown component ${comp.type}`);
      }
    }
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = x[i] * gain[i];
    return out;
  });
}

test('silence, empty and tiny inputs: −Infinity, never NaN', () => {
  const allInf = (m) => {
    for (const k of ['integrated', 'momentaryMax', 'shortTermMax', 'samplePeakDb', 'truePeakDb']) {
      assert.equal(m[k], -Infinity, k);
    }
  };
  allInf(measureLoudness([new Float32Array(48000 * 2), new Float32Array(48000 * 2)], 48000));
  allInf(measureLoudness([new Float32Array(100)], 44100));
  allInf(measureLoudness([new Float32Array(0), new Float32Array(0)], 44100));
  allInf(measureLoudness([], 44100));
  allInf(measureLoudness([new Float32Array(1)], 44100));

  const one = measureLoudness([new Float32Array([0.5])], 48000);
  for (const k of Object.keys(one)) assert.ok(!Number.isNaN(one[k]), `1 sample: ${k}`);
  close(one.samplePeakDb, -6.0206, 1e-3, '1 sample peak');
  close(one.truePeakDb, -6.0206, 1e-3, '1 sample true peak');

  const meter = new LoudnessMeter(48000, 2);
  assert.equal(meter.integrated(), -Infinity);
  assert.equal(meter.momentary(), -Infinity);
  assert.equal(meter.shortTerm(), -Infinity);
  meter.process([new Float32Array(48000), new Float32Array(48000)], 48000);
  assert.equal(meter.integrated(), -Infinity);
  assert.equal(meter.momentary(), -Infinity);
  assert.equal(meter.shortTerm(), -Infinity);
  assert.equal(meter.momentaryMax(), -Infinity);
  meter.process([new Float32Array(0), new Float32Array(0)], 0);
  assert.equal(meter.integrated(), -Infinity);
});

test('NaN or Infinity in the input never produces NaN and the meter recovers', () => {
  const sr = 48000;
  const tone = sine(sr, 997, 0.5, 3);
  const dirty = Float32Array.from(tone);
  dirty[1000] = NaN;
  dirty[50000] = Infinity;
  const m = measureLoudness([dirty, tone], sr);
  for (const k of ['integrated', 'momentaryMax', 'shortTermMax', 'samplePeakDb']) assert.ok(!Number.isNaN(m[k]), k);
  assert.ok(!Number.isNaN(m.truePeakDb));
  // The two bad samples count as silence: the reading is practically the clean one.
  close(m.integrated, measureLoudness([tone, tone], sr).integrated, 0.01, 'reading with two bad samples');
  assert.equal(m.samplePeakDb, Infinity, 'an infinite sample is an infinite peak, not NaN');
});

test('signals shorter than one 400 ms block are measured over their whole length', () => {
  const sr = 48000;
  const tone = sine(sr, 997, 1, 0.25);
  const m = measureLoudness([tone, tone], sr);
  close(m.integrated, 0, 0.1, 'integrated of a 250 ms tone');
  close(m.momentaryMax, 0, 0.1, 'momentaryMax of a 250 ms tone');
  close(m.shortTermMax, 0, 0.1, 'shortTermMax of a 250 ms tone');
  // 2 s: integrated and momentary are standard, short-term (3 s window) uses the whole signal.
  const longer = sine(sr, 997, 1, 2);
  const m2 = measureLoudness([longer, longer], sr);
  close(m2.integrated, 0, 0.01, 'integrated of a 2 s tone');
  close(m2.momentaryMax, 0, 0.01, 'momentaryMax of a 2 s tone');
  close(m2.shortTermMax, 0, 0.01, 'shortTermMax of a 2 s tone');
  // Short and below the absolute gate → nothing.
  const faint = sine(sr, 997, 1e-4, 0.2);
  assert.equal(measureLoudness([faint, faint], sr).integrated, -Infinity);
});

test('channels of different lengths: the shorter ones end in silence', () => {
  const sr = 44100;
  const tone = sine(sr, 997, 0.5, 4);
  const half = tone.subarray(0, tone.length / 2);
  const padded = new Float32Array(tone.length);
  padded.set(half);
  const a = measureLoudness([tone, half], sr);
  const b = measureLoudness([tone, padded], sr);
  assert.equal(a.integrated, b.integrated);
  assert.ok(Number.isFinite(a.integrated));
});

// ------------------------------------------------------------------------------------------
// Streaming meter

test('LoudnessMeter fed in 128-sample blocks equals measureLoudness on the whole signal', () => {
  for (const sr of [44100, 48000]) {
    const sec = (s) => Math.round(s * sr);
    const left = concat(noise(sec(2.5), 3, 0.4), noise(sec(1.7), 4, 0.02), sine(sr, 300, 0.5, 2.3), new Float32Array(sec(0.8)), noise(sec(1.9), 5, 0.3));
    const right = concat(noise(sec(2.5), 6, 0.3), noise(sec(1.7), 7, 0.03), sine(sr, 450, 0.4, 2.3), new Float32Array(sec(0.8)), noise(sec(1.9), 8, 0.35));
    const whole = measureLoudness([left, right], sr);

    const meter = new LoudnessMeter(sr, 2);
    for (let pos = 0; pos < left.length; pos += 128) {
      const n = Math.min(128, left.length - pos);
      meter.process([left.subarray(pos, pos + n), right.subarray(pos, pos + n)], n);
    }
    close(meter.integrated(), whole.integrated, 0.01, `${sr} Hz integrated`);
    close(meter.integrated(), whole.integrated, 1e-9, `${sr} Hz integrated (tight)`);
    close(meter.momentaryMax(), whole.momentaryMax, 1e-9, `${sr} Hz momentary max`);
    close(meter.shortTermMax(), whole.shortTermMax, 1e-9, `${sr} Hz short-term max`);

    // Same again with the (channels, n, offset) form and irregular block sizes.
    const meter2 = new LoudnessMeter(sr, 2);
    const rand = seededRandom(sr);
    for (let pos = 0; pos < left.length;) {
      const n = Math.min(left.length - pos, 1 + Math.floor(rand() * 9000));
      meter2.process([left, right], n, pos);
      pos += n;
    }
    close(meter2.integrated(), whole.integrated, 1e-9, `${sr} Hz integrated, irregular blocks`);
    assert.equal(meter2.blockCount, meter.blockCount);
  }
});

test('momentary (400 ms) and short-term (3 s) windows', () => {
  const sr = 48000;
  const tone = sine(sr, 997, 1, 10);
  const meter = new LoudnessMeter(sr, 2);
  const feed = (from, to) => meter.process([tone, tone], Math.round((to - from) * sr), Math.round(from * sr));

  feed(0, 0.3);
  assert.equal(meter.integrated(), -Infinity, 'no complete gating block yet');
  assert.equal(meter.blockCount, 0);
  feed(0.3, 0.4);
  close(meter.momentary(), 0, 0.01, 'momentary after 400 ms');
  close(meter.integrated(), 0, 0.01, 'integrated after the first block');
  assert.equal(meter.blockCount, 1);
  // Short-term treats the time before the start as silence: 0.4 s of a 3 s window.
  close(meter.shortTerm(), 10 * Math.log10(0.4 / 3), 0.02, 'short-term after 400 ms');
  feed(0.4, 1.5);
  close(meter.shortTerm(), 10 * Math.log10(1.5 / 3), 0.02, 'short-term after 1.5 s');
  assert.equal(meter.shortTermMax(), -Infinity, 'no complete 3 s window yet');
  feed(1.5, 3);
  close(meter.shortTerm(), 0, 0.01, 'short-term after 3 s');
  close(meter.shortTermMax(), 0, 0.01, 'short-term max after 3 s');
  assert.equal(meter.blockCount, 27);

  // Now silence: momentary falls to −∞ within 400 ms, short-term decays over 3 s, integrated holds.
  const silence = new Float32Array(sr * 4);
  meter.process([silence, silence], Math.round(0.2 * sr));
  close(meter.momentary(), 10 * Math.log10(0.5), 0.05, 'momentary 200 ms into silence');
  meter.process([silence, silence], Math.round(0.3 * sr));
  assert.ok(meter.momentary() < -60, `momentary 500 ms into silence: ${meter.momentary()}`);
  close(meter.shortTerm(), 10 * Math.log10(2.5 / 3), 0.02, 'short-term 500 ms into silence');
  meter.process([silence, silence], Math.round(3 * sr));
  assert.ok(meter.shortTerm() < -60);
  // The silent blocks are gated out; the three blocks straddling the end (75/50/25 % tone) stay:
  // (27 + 0.75 + 0.5 + 0.25) / 30 → −0.22 LU. Without gating it would read −3.7 LU.
  close(meter.integrated(), 10 * Math.log10(28.5 / 30), 0.02, 'integrated ignores the silence (gated)');
  close(meter.momentaryMax(), 0, 0.01, 'momentary max is held');
  close(meter.shortTermMax(), 0, 0.01, 'short-term max is held');
});

test('measureLoudness reports the loudest momentary and short-term windows', () => {
  const sr = 44100;
  // 4 s at −30, a 1 s burst at −10, 4 s at −30 (stereo 997 Hz).
  const a = Math.pow(10, -30 / 20), b = Math.pow(10, -10 / 20);
  const x = concat(sine(sr, 997, a, 4), sine(sr, 997, b, 1), sine(sr, 997, a, 4));
  const m = measureLoudness([x, x], sr);
  close(m.momentaryMax, -10, 0.05, 'momentary max = the burst');
  // Best 3 s window: 1 s burst + 2 s of the quiet level.
  close(m.shortTermMax, 10 * Math.log10((1 * 0.1 + 2 * 0.001) / 3), 0.05, 'short-term max');
  assert.ok(m.shortTermMax < m.momentaryMax);
  // Integrated: the mean power of all blocks is 0.0124 (burst = 0.1, rest = 0.001), so the
  // relative threshold (0.00124) removes the quiet blocks. What remains are the 7 blocks inside
  // the burst and the 2 × 3 blocks overlapping it by 25/50/75 %.
  const partial = (f) => f * 0.1 + (1 - f) * 0.001;
  const gatedMean = (7 * 0.1 + 2 * (partial(0.25) + partial(0.5) + partial(0.75))) / 13;
  close(m.integrated, 10 * Math.log10(gatedMean), 0.03, 'integrated (gated to the burst)');
  close(m.integrated, referenceIntegrated([x, x], sr), 0.001, 'integrated vs reference implementation');
});

test('reset() restarts the measurement', () => {
  const sr = 48000;
  const loud = sine(sr, 997, 1, 2);
  const quiet = sine(sr, 997, 0.1, 2);
  const meter = new LoudnessMeter(sr, 1);
  meter.process([loud], loud.length);
  close(meter.integrated(), -3.01, 0.05, 'before reset');
  meter.reset();
  assert.equal(meter.integrated(), -Infinity);
  assert.equal(meter.momentary(), -Infinity);
  assert.equal(meter.blockCount, 0);
  meter.process([quiet], quiet.length);
  close(meter.integrated(), -23.01, 0.05, 'after reset');
  close(meter.momentaryMax(), -23.01, 0.05, 'max after reset');
});

test('LoudnessMeter: missing channels count as silence; custom weights; long runs grow the history', () => {
  const sr = 48000;
  const tone = sine(sr, 997, 1, 2);
  const meter = new LoudnessMeter(sr, 2);
  meter.process([tone], tone.length); // second channel not connected
  close(meter.integrated(), -3.01, 0.05, 'one of two channels');

  const weighted = new LoudnessMeter(sr, 2, { weights: [1, 0] });
  weighted.process([new Float32Array(tone.length), tone], tone.length);
  assert.equal(weighted.integrated(), -Infinity, 'weight 0 channel is ignored');

  // More than 1024 gating blocks (> 102 s): the block list must grow transparently.
  const long = new LoudnessMeter(8000, 1);
  const chunk = sine(8000, 997, 0.5, 1);
  for (let i = 0; i < 130; i++) long.process([chunk], chunk.length);
  assert.ok(long.blockCount > 1024);
  // (at an 8 kHz sample rate the K-weighting curve is warped by a few tenths of a dB at 1 kHz)
  close(long.integrated(), -9.03, 0.3, 'long run');
  assert.throws(() => new LoudnessMeter(48000, 0), RangeError);
});

// ------------------------------------------------------------------------------------------
// Peaks

test('true peak: a sine at fs/4 sampled at 45° reads 0.0 dBTP while the sample peak reads −3.01', () => {
  for (const sr of [44100, 48000]) {
    // Samples are ±0.7071 only; the waveform between them reaches 1.0.
    const raw = sine(sr, sr / 4, 1, 1, Math.PI / 4);
    // Fade the ends: an abrupt start/stop is itself a transient with inter-sample overshoot
    // (checked separately below) and would hide the steady-state reading.
    const x = faded(raw, 2000);
    close(samplePeakDb([x]), -3.0103, 0.001, `${sr} sample peak`);
    close(truePeakDb([x]), 0.0, 0.1, `${sr} true peak`);
    close(truePeakDb([x]), 0.0, 0.01, `${sr} true peak (tight)`);
    const m = measureLoudness([x, x], sr);
    close(m.truePeakDb, 0.0, 0.01, 'measureLoudness.truePeakDb');
    close(m.samplePeakDb, -3.0103, 0.001, 'measureLoudness.samplePeakDb');

    // With hard edges the reading includes the start/stop transient: still within 0.2 dB here.
    const hard = truePeakDb([raw]);
    assert.ok(hard >= -0.01 && hard < 0.2, `${sr} hard-edged: ${hard}`);
  }
});

test('true peak of sines between the samples matches the analytic peak', () => {
  const n = 20000;
  for (const [ratio, phase] of [[1 / 8, Math.PI / 8], [1 / 6, Math.PI / 6], [0.0208, 0.4], [0.31, 0.2], [0.1, 1], [0.2, 0.1]]) {
    for (const amp of [1, 0.25]) {
      const x = faded(sine(1, ratio, amp, n, phase), 2000);
      const tp = truePeakDb([x]);
      const sp = samplePeakDb([x]);
      close(tp, 20 * Math.log10(amp), 0.05, `f = ${ratio}·fs, amp ${amp}`);
      assert.ok(tp >= sp, 'true peak ≥ sample peak');
    }
  }
  // fs/8 at 22.5°: sample peak is cos(22.5°) = −0.69 dB.
  const x = faded(sine(1, 1 / 8, 1, n, Math.PI / 8), 2000);
  close(samplePeakDb([x]), 20 * Math.log10(Math.cos(Math.PI / 8)), 0.001, 'sample peak');
  close(truePeakDb([x]), 0, 0.02, 'true peak');
});

test('true peak: never below the sample peak; impulse, DC, silence, tiny inputs', () => {
  for (const seed of [1, 2, 3]) {
    const x = noise(5000, seed, 0.5);
    const tp = truePeakDb([x]), sp = samplePeakDb([x]);
    assert.ok(tp >= sp, `noise seed ${seed}`);
    assert.ok(tp < sp + 20 * Math.log10(2.5), 'bounded overshoot');
  }
  const impulse = new Float32Array(200);
  impulse[100] = 0.5;
  close(truePeakDb([impulse]), -6.0206, 1e-6, 'impulse: the peak is the sample');
  // A constant level switched on and off: the band-limited waveform overshoots the step
  // (ideal value 13.7 % = +1.1 dB), a meter must show it.
  const dc = new Float32Array(1000).fill(0.5);
  const dcTp = truePeakDb([dc]);
  assert.ok(dcTp > -6.02 + 0.8 && dcTp < -6.02 + 1.3, `DC block: ${dcTp}`);
  assert.equal(truePeakDb([new Float32Array(500)]), -Infinity);
  assert.equal(truePeakDb([new Float32Array(0)]), -Infinity);
  assert.equal(truePeakDb([]), -Infinity);
  assert.equal(samplePeakDb([]), -Infinity);
  assert.equal(samplePeakDb([new Float32Array(3)]), -Infinity);
  close(truePeakDb([new Float32Array([0.5])]), -6.0206, 1e-3, 'one sample');
  close(truePeakDb(new Float32Array([0, -0.25, 0])), -12.04, 0.01, 'bare array, negative peak');
  // Max over channels.
  const quiet = faded(sine(48000, 1000, 0.1, 0.5), 500), loud = faded(sine(48000, 1000, 0.8, 0.5), 500);
  close(truePeakDb([quiet, loud]), 20 * Math.log10(0.8), 0.01, 'max over channels');
  close(samplePeakDb([quiet, loud]), 20 * Math.log10(0.8), 0.01, 'sample peak over channels');
  const withNaN = Float32Array.from(loud);
  withNaN[10] = NaN;
  assert.ok(!Number.isNaN(truePeakDb([withNaN])));
});

test('true peak: long signals (block skipping) give the same answer as the direct computation', () => {
  // Quiet material with one loud inter-sample event in the middle and peaks near both ends.
  const sr = 48000;
  const n = sr * 3;
  const x = noise(n, 11, 0.05);
  const burst = faded(sine(sr, sr / 4, 0.9, 0.02, Math.PI / 4), 200);
  x.set(burst, 70000);
  x[5] = 0.6; x[n - 7] = -0.62;
  const got = truePeakDb([x]);
  // Direct evaluation with the published kernels, zero-padded on both sides.
  const taps = TRUE_PEAK_PHASES[0].length;
  const padded = new Float64Array(n + 2 * taps);
  padded.set(x, taps);
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(x[i]));
  for (let i = 0; i + taps <= padded.length; i++) {
    for (const h of TRUE_PEAK_PHASES) {
      let s = 0;
      for (let k = 0; k < taps; k++) s += padded[i + k] * h[k];
      peak = Math.max(peak, Math.abs(s));
    }
  }
  close(got, 20 * Math.log10(peak), 1e-9, 'block-skipping result');
  assert.ok(got > 20 * Math.log10(0.9) - 0.05, 'the inter-sample burst is found');
});

test('true-peak interpolator: 3 phases of 24 taps, unity DC gain, symmetric, accurate in the audio band', () => {
  assert.equal(TRUE_PEAK_PHASES.length, 3);
  assert.equal(TRUE_PEAK_LATENCY, 12);
  for (const h of TRUE_PEAK_PHASES) {
    assert.equal(h.length, 24);
    close(h.reduce((a, v) => a + v, 0), 1, 1e-12, 'DC gain');
  }
  // Quarter and three-quarter phases mirror each other; the half phase is symmetric.
  for (let k = 0; k < 24; k++) {
    close(TRUE_PEAK_PHASES[0][k], TRUE_PEAK_PHASES[2][23 - k], 1e-12, 'mirror');
    close(TRUE_PEAK_PHASES[1][k], TRUE_PEAK_PHASES[1][23 - k], 1e-12, 'symmetry');
  }
  // Each phase must be a fractional delay: response ≈ exp(jω·(p+1)/4). Error under 0.2 % (0.02 dB)
  // up to 0.4·fs.
  for (let f = 0.005; f <= 0.4; f += 0.005) {
    const w = 2 * Math.PI * f;
    TRUE_PEAK_PHASES.forEach((h, p) => {
      let re = 0, im = 0;
      for (let k = 0; k < 24; k++) {
        const d = k - 11; // tap position relative to the sample before the interpolated point
        re += h[k] * Math.cos(w * d);
        im += h[k] * Math.sin(w * d);
      }
      const frac = (p + 1) / 4;
      const err = Math.hypot(re - Math.cos(w * frac), im - Math.sin(w * frac));
      assert.ok(err < 2e-3, `phase ${p} at ${f}·fs: error ${err}`);
    });
  }
});

test('TruePeakMeter (streaming) agrees with truePeakDb and holds the maximum', () => {
  const sr = 48000;
  const left = concat(noise(3000, 5, 0.2), faded(sine(sr, sr / 4, 0.8, 0.05, Math.PI / 4), 300), noise(3000, 6, 0.1));
  const right = concat(noise(3000, 7, 0.3), faded(sine(sr, sr / 6, 0.5, 0.05, Math.PI / 6), 300), noise(3000, 8, 0.1));
  const want = truePeakDb([left, right]);

  const meter = new TruePeakMeter(2);
  let blockMax = 0;
  for (let pos = 0; pos < left.length; pos += 128) {
    const n = Math.min(128, left.length - pos);
    blockMax = Math.max(blockMax, meter.process([left, right], n, pos));
  }
  // Flush the interpolator's delay with silence so the last samples are seen too.
  meter.process([new Float32Array(64), new Float32Array(64)], 64);
  close(meter.peakDb, want, 1e-9, 'streaming vs offline');
  close(20 * Math.log10(meter.peak), want, 1e-9, 'linear peak');
  assert.ok(blockMax <= meter.peak + 1e-12);

  // Different block sizes, same answer.
  const meter2 = new TruePeakMeter(2);
  meter2.process([left, right], 1000, 0);
  meter2.process([left, right], left.length - 1000, 1000);
  meter2.process([new Float32Array(64), new Float32Array(64)]);
  close(meter2.peakDb, want, 1e-9, 'other block sizes');

  // The per-block return value is that block's peak, not the held maximum.
  const quietBlock = meter.process([new Float32Array(256), new Float32Array(256)], 256);
  assert.equal(quietBlock, 0);
  close(meter.peakDb, want, 1e-9, 'maximum is held');
  meter.reset();
  assert.equal(meter.peak, 0);
  assert.equal(meter.peakDb, -Infinity);
  assert.equal(meter.process([], 0), 0);
});
