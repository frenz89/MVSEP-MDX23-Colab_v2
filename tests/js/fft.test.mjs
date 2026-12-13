import { test } from 'node:test';
import assert from 'node:assert/strict';

import { FFT, RealFFT, hann } from '../../studio/web/js/dsp/fft.js';
import { seededRandom } from '../../studio/web/js/dsp/util.js';

function randomComplex(n, seed) {
  const rand = seededRandom(seed);
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < n; i++) { re[i] = rand() * 2 - 1; im[i] = rand() * 2 - 1; }
  return { re, im };
}

// Straight O(n²) definition: X[k] = Σ x[t]·exp(−2πi·k·t/n).
function naiveDft(re, im) {
  const n = re.length;
  const R = new Float64Array(n), I = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let sr = 0, si = 0;
    for (let t = 0; t < n; t++) {
      const a = (-2 * Math.PI * ((k * t) % n)) / n;
      const c = Math.cos(a), s = Math.sin(a);
      sr += re[t] * c - im[t] * s;
      si += re[t] * s + im[t] * c;
    }
    R[k] = sr; I[k] = si;
  }
  return { re: R, im: I };
}

function maxDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

test('forward matches the naive DFT for n = 1 … 64 (Float64, 1e-9)', () => {
  for (const n of [1, 2, 4, 8, 16, 32, 64]) {
    const x = randomComplex(n, 100 + n);
    const want = naiveDft(x.re, x.im);
    const re = Float64Array.from(x.re), im = Float64Array.from(x.im);
    new FFT(n).forward(re, im);
    assert.ok(maxDiff(re, want.re) < 1e-9, `n=${n} real part: ${maxDiff(re, want.re)}`);
    assert.ok(maxDiff(im, want.im) < 1e-9, `n=${n} imaginary part: ${maxDiff(im, want.im)}`);
  }
});

test('forward matches the naive DFT at larger sizes on selected bins (odd and even log2)', () => {
  for (const n of [128, 512, 2048, 8192]) {
    const x = randomComplex(n, n);
    const re = Float64Array.from(x.re), im = Float64Array.from(x.im);
    new FFT(n).forward(re, im);
    for (const k of [0, 1, 2, 3, n / 4 - 1, n / 4, n / 2 - 1, n / 2, n / 2 + 1, (3 * n) / 4 + 5, n - 1]) {
      let sr = 0, si = 0;
      for (let t = 0; t < n; t++) {
        const a = (-2 * Math.PI * ((k * t) % n)) / n;
        sr += x.re[t] * Math.cos(a) - x.im[t] * Math.sin(a);
        si += x.re[t] * Math.sin(a) + x.im[t] * Math.cos(a);
      }
      assert.ok(Math.abs(re[k] - sr) < 1e-9 && Math.abs(im[k] - si) < 1e-9, `n=${n} bin ${k}`);
    }
  }
});

test('inverse(forward(x)) == x for every size up to 65536', () => {
  for (let n = 1; n <= 65536; n *= 2) {
    const x = randomComplex(n, 7 * n + 1);
    const re = Float64Array.from(x.re), im = Float64Array.from(x.im);
    const fft = new FFT(n);
    fft.forward(re, im);
    fft.inverse(re, im);
    assert.ok(maxDiff(re, x.re) < 1e-12 && maxDiff(im, x.im) < 1e-12, `n=${n}: ${maxDiff(re, x.re)}`);
  }
});

test('inverse matches the definition (conjugate kernel, 1/n scaling)', () => {
  const n = 32;
  const X = randomComplex(n, 5);
  const re = Float64Array.from(X.re), im = Float64Array.from(X.im);
  new FFT(n).inverse(re, im);
  for (let t = 0; t < n; t++) {
    let sr = 0, si = 0;
    for (let k = 0; k < n; k++) {
      const a = (2 * Math.PI * k * t) / n;
      sr += X.re[k] * Math.cos(a) - X.im[k] * Math.sin(a);
      si += X.re[k] * Math.sin(a) + X.im[k] * Math.cos(a);
    }
    assert.ok(Math.abs(re[t] - sr / n) < 1e-12 && Math.abs(im[t] - si / n) < 1e-12, `sample ${t}`);
  }
});

test('Parseval: Σ|x|² = Σ|X|² / n', () => {
  for (const n of [8, 64, 1024, 65536]) {
    const x = randomComplex(n, n + 3);
    let et = 0;
    for (let i = 0; i < n; i++) et += x.re[i] ** 2 + x.im[i] ** 2;
    new FFT(n).forward(x.re, x.im);
    let ef = 0;
    for (let i = 0; i < n; i++) ef += x.re[i] ** 2 + x.im[i] ** 2;
    assert.ok(Math.abs(ef / n - et) < 1e-10 * et, `n=${n}: ${ef / n} vs ${et}`);
  }
});

test('known transforms at 65536: impulse → flat, complex exponential → one bin, DC', () => {
  const n = 65536;
  const fft = new FFT(n);
  let re = new Float64Array(n), im = new Float64Array(n);
  re[0] = 1;
  fft.forward(re, im);
  for (let k = 0; k < n; k++) if (re[k] !== 1 || im[k] !== 0) assert.fail(`impulse: bin ${k} = ${re[k]} + ${im[k]}i`);

  // Delayed impulse: X[k] = exp(−2πi·k·d/n)
  re = new Float64Array(n); im = new Float64Array(n);
  re[3] = 1;
  fft.forward(re, im);
  for (const k of [0, 1, 1000, 32768, 65535]) {
    const a = (-2 * Math.PI * ((k * 3) % n)) / n;
    assert.ok(Math.abs(re[k] - Math.cos(a)) < 1e-12 && Math.abs(im[k] - Math.sin(a)) < 1e-12, `delayed impulse bin ${k}`);
  }

  const bin = 12345;
  re = new Float64Array(n); im = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    const a = (2 * Math.PI * ((bin * t) % n)) / n;
    re[t] = Math.cos(a); im[t] = Math.sin(a);
  }
  fft.forward(re, im);
  let leak = 0;
  for (let k = 0; k < n; k++) if (k !== bin) leak = Math.max(leak, Math.hypot(re[k], im[k]));
  assert.ok(Math.abs(re[bin] - n) < 1e-7 && Math.abs(im[bin]) < 1e-7, `peak ${re[bin]} + ${im[bin]}i`);
  assert.ok(leak < 1e-8, `leakage ${leak}`);

  re = new Float64Array(n).fill(0.5); im = new Float64Array(n);
  fft.forward(re, im);
  assert.ok(Math.abs(re[0] - n / 2) < 1e-9);
  assert.ok(Math.abs(re[1]) < 1e-9 && Math.abs(re[n / 2]) < 1e-9);
});

test('linearity and real-input Hermitian symmetry', () => {
  const n = 256;
  const a = randomComplex(n, 1), b = randomComplex(n, 2);
  const sum = { re: new Float64Array(n), im: new Float64Array(n) };
  for (let i = 0; i < n; i++) { sum.re[i] = 2 * a.re[i] - 3 * b.re[i]; sum.im[i] = 2 * a.im[i] - 3 * b.im[i]; }
  const fft = new FFT(n);
  fft.forward(a.re, a.im); fft.forward(b.re, b.im); fft.forward(sum.re, sum.im);
  for (let k = 0; k < n; k++) {
    assert.ok(Math.abs(sum.re[k] - (2 * a.re[k] - 3 * b.re[k])) < 1e-11);
    assert.ok(Math.abs(sum.im[k] - (2 * a.im[k] - 3 * b.im[k])) < 1e-11);
  }
  const x = randomComplex(n, 3);
  x.im.fill(0);
  fft.forward(x.re, x.im);
  for (let k = 1; k < n / 2; k++) {
    assert.ok(Math.abs(x.re[k] - x.re[n - k]) < 1e-12 && Math.abs(x.im[k] + x.im[n - k]) < 1e-12, `bin ${k}`);
  }
});

test('works on Float32Array (single-precision accuracy)', () => {
  const n = 1024;
  const x = randomComplex(n, 11);
  const re = Float32Array.from(x.re), im = Float32Array.from(x.im);
  const ref = { re: Float64Array.from(re), im: Float64Array.from(im) };
  const fft = new FFT(n);
  fft.forward(re, im);
  fft.forward(ref.re, ref.im);
  assert.ok(maxDiff(re, ref.re) < 1e-3 && maxDiff(im, ref.im) < 1e-3);
  fft.inverse(re, im);
  assert.ok(maxDiff(re, x.re) < 1e-5 && maxDiff(im, x.im) < 1e-5);
});

test('rejects sizes that are not a power of two, and arrays of the wrong length', () => {
  for (const n of [0, 3, 5, 6, 7, 12, 100, 1000, 1023, 65535, -8, 1.5, NaN, Infinity, undefined, '8x']) {
    assert.throws(() => new FFT(n), RangeError, `FFT(${n})`);
  }
  for (const n of [1, 2, 4, 1024, 65536]) assert.equal(new FFT(n).n, n);
  const fft = new FFT(8);
  assert.throws(() => fft.forward(new Float64Array(4), new Float64Array(8)), RangeError);
  assert.throws(() => fft.inverse(new Float64Array(8), new Float64Array(16)), RangeError);
  for (const n of [0, 1, 3, 12, 1000]) assert.throws(() => new RealFFT(n), RangeError, `RealFFT(${n})`);
});

test('silence in → silence out (no NaN), size 1 is the identity', () => {
  const fft = new FFT(64);
  const re = new Float64Array(64), im = new Float64Array(64);
  fft.forward(re, im);
  assert.ok(re.every((v) => v === 0) && im.every((v) => v === 0));
  fft.inverse(re, im);
  assert.ok(re.every((v) => v === 0) && im.every((v) => v === 0));
  const one = new FFT(1);
  const r = new Float64Array([0.25]), i = new Float64Array([-0.5]);
  one.forward(r, i);
  assert.deepEqual([r[0], i[0]], [0.25, -0.5]);
  one.inverse(r, i);
  assert.deepEqual([r[0], i[0]], [0.25, -0.5]);
});

test('RealFFT: half spectrum equals the complex FFT of the same real signal; exact round trip', () => {
  for (let n = 2; n <= 8192; n *= 2) {
    const rand = seededRandom(n + 17);
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = rand() * 2 - 1;
    const full = { re: Float64Array.from(x), im: new Float64Array(n) };
    new FFT(n).forward(full.re, full.im);
    const rfft = new RealFFT(n);
    const re = new Float64Array(n / 2 + 1), im = new Float64Array(n / 2 + 1);
    const before = Float64Array.from(x);
    rfft.forward(x, re, im);
    assert.deepEqual(x, before, 'input untouched');
    for (let k = 0; k <= n / 2; k++) {
      assert.ok(Math.abs(re[k] - full.re[k]) < 1e-10 && Math.abs(im[k] - full.im[k]) < 1e-10, `n=${n} bin ${k}`);
    }
    const back = new Float64Array(n);
    rfft.inverse(re, im, back);
    assert.ok(maxDiff(back, x) < 1e-13, `n=${n} round trip ${maxDiff(back, x)}`);
  }
});

test('RealFFT: accepts Float32 input and longer output arrays; checks lengths', () => {
  const n = 512;
  const rand = seededRandom(4);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = rand() - 0.5;
  const rfft = new RealFFT(n);
  const re = new Float64Array(n), im = new Float64Array(n); // longer than n/2 + 1 is fine
  rfft.forward(x, re, im);
  const back = new Float32Array(n);
  rfft.inverse(re, im, back);
  assert.ok(maxDiff(back, x) < 1e-7);
  assert.throws(() => rfft.forward(new Float32Array(100), re, im), RangeError);
  assert.throws(() => rfft.forward(x, new Float64Array(n / 2), im), RangeError);
  assert.throws(() => rfft.inverse(re, im, new Float32Array(n - 1)), RangeError);
});

test('hann: values, periodic vs symmetric, overlap-add to a constant', () => {
  const p = hann(8);
  assert.ok(p instanceof Float64Array);
  const wantPeriodic = [0, 0.1464466094067262, 0.5, 0.8535533905932737, 1, 0.8535533905932737, 0.5, 0.1464466094067262];
  for (let i = 0; i < 8; i++) assert.ok(Math.abs(p[i] - wantPeriodic[i]) < 1e-15, `periodic[${i}]`);
  assert.deepEqual(Array.from(hann(8, true)), Array.from(p), 'periodic is the default');

  const s = hann(9, false);
  assert.equal(s[0], 0);
  assert.ok(Math.abs(s[8]) < 1e-15, 'symmetric window ends at 0');
  assert.ok(Math.abs(s[4] - 1) < 1e-15);
  for (let i = 0; i < 9; i++) assert.ok(Math.abs(s[i] - s[8 - i]) < 1e-15, 'symmetric');
  // The periodic window of length n is the symmetric window of length n + 1 without its last point.
  const s9 = hann(9, false);
  for (let i = 0; i < 8; i++) assert.ok(Math.abs(p[i] - s9[i]) < 1e-15);

  // Constant overlap-add: hop n/2 → 1, hop n/4 → 2.
  const n = 1024;
  const w = hann(n);
  for (let i = 0; i < n / 2; i++) assert.ok(Math.abs(w[i] + w[i + n / 2] - 1) < 1e-14);
  for (let i = 0; i < n / 4; i++) {
    assert.ok(Math.abs(w[i] + w[i + n / 4] + w[i + n / 2] + w[i + (3 * n) / 4] - 2) < 1e-14);
  }

  assert.equal(hann(0).length, 0);
  assert.deepEqual(Array.from(hann(1)), [1]);
  assert.deepEqual(Array.from(hann(1, false)), [1]);
  assert.deepEqual(Array.from(hann(2)), [0, 1]);
  assert.ok(hann(2, false).every((v) => !Number.isNaN(v)));
});
