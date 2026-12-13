import { test } from 'node:test';
import assert from 'node:assert/strict';

import { stftProcess, stftFrameCount } from '../../studio/web/js/dsp/stft.js';
import { seededRandom } from '../../studio/web/js/dsp/util.js';

function whiteNoise(n, seed, amp = 1) {
  const rand = seededRandom(seed);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = (rand() * 2 - 1) * amp;
  return x;
}

function maxError(a, b, from = 0, to = a.length) {
  let m = 0;
  for (let i = from; i < to; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

test('identity callback reconstructs white noise: < 1e-5 inside, < 1e-4 at the edges, same length', () => {
  const x = whiteNoise(30000, 1);
  for (const [fftSize, hop] of [[2048, 512], [2048, 1024], [1024, 256], [512, 128], [4096, 1024], [256, 32]]) {
    const y = stftProcess(x, { fftSize, hop, onFrame: () => {} });
    assert.ok(y instanceof Float32Array);
    assert.equal(y.length, x.length, `fftSize ${fftSize} hop ${hop}: length`);
    const interior = maxError(x, y, fftSize, x.length - fftSize);
    const head = maxError(x, y, 0, fftSize);
    const tail = maxError(x, y, x.length - fftSize, x.length);
    assert.ok(interior < 1e-5, `fftSize ${fftSize} hop ${hop}: interior error ${interior}`);
    assert.ok(head < 1e-4 && tail < 1e-4, `fftSize ${fftSize} hop ${hop}: edge error ${head} / ${tail}`);
    // In fact the whole signal comes back to float32 rounding.
    assert.ok(Math.max(interior, head, tail) < 5e-7, `fftSize ${fftSize} hop ${hop}: ${Math.max(interior, head, tail)}`);
  }
});

test('reconstruction is exact for hops that do not divide the window, and for odd lengths', () => {
  const x = whiteNoise(12347, 2);
  for (const [fftSize, hop] of [[1024, 300], [1024, 511], [512, 100], [64, 7], [16, 1], [2, 1]]) {
    const y = stftProcess(x, { fftSize, hop });
    assert.equal(y.length, x.length);
    const err = maxError(x, y);
    assert.ok(err < 1e-6, `fftSize ${fftSize} hop ${hop}: error ${err}`);
  }
});

test('default options (fftSize 2048, hop 512) and no callback', () => {
  const x = whiteNoise(9000, 3);
  let frames = 0;
  let size = 0;
  const y = stftProcess(x, { onFrame: (re) => { frames++; size = re.length; } });
  assert.equal(size, 2048);
  assert.equal(frames, stftFrameCount(9000, 2048, 512));
  assert.ok(maxError(x, y) < 5e-7);
  assert.ok(maxError(x, stftProcess(x)) < 5e-7);
});

test('short, 1-sample and empty signals', () => {
  for (const n of [1, 2, 3, 100, 511, 512, 513, 2047, 2048, 2049]) {
    const x = whiteNoise(n, 10 + n);
    const y = stftProcess(x, { fftSize: 2048, hop: 512, onFrame: () => {} });
    assert.equal(y.length, n);
    assert.ok(maxError(x, y) < 5e-7, `length ${n}: ${maxError(x, y)}`);
  }
  let called = 0;
  const empty = stftProcess(new Float32Array(0), { onFrame: () => called++ });
  assert.equal(empty.length, 0);
  assert.equal(called, 0);
  const silent = stftProcess(new Float32Array(5000), { onFrame: () => {} });
  assert.ok(silent.every((v) => v === 0), 'silence stays silent');
});

test('a callback that zeroes every bin yields exact silence', () => {
  const x = whiteNoise(20000, 4);
  const y = stftProcess(x, { fftSize: 1024, hop: 256, onFrame: (re, im) => { re.fill(0); im.fill(0); } });
  assert.equal(y.length, x.length);
  for (let i = 0; i < y.length; i++) if (y[i] !== 0) assert.fail(`sample ${i} = ${y[i]}`);
});

test('a uniform spectral gain is a plain gain', () => {
  const x = whiteNoise(15000, 5, 0.8);
  const y = stftProcess(x, {
    fftSize: 1024, hop: 256,
    onFrame: (re, im) => { for (let k = 0; k < re.length; k++) { re[k] *= 0.25; im[k] *= 0.25; } },
  });
  for (let i = 0; i < x.length; i++) {
    if (Math.abs(y[i] - 0.25 * x[i]) > 2e-7) assert.fail(`sample ${i}: ${y[i]} vs ${0.25 * x[i]}`);
  }
});

test('the callback sees a full Hermitian spectrum of length fftSize, frame indices in order', () => {
  const fftSize = 256, hop = 64;
  const x = whiteNoise(4000, 6);
  const indices = [];
  stftProcess(x, {
    fftSize, hop,
    onFrame: (re, im, m) => {
      indices.push(m);
      assert.ok(re instanceof Float64Array && im instanceof Float64Array);
      assert.equal(re.length, fftSize);
      assert.equal(im.length, fftSize);
      for (let k = 1; k < fftSize / 2; k++) {
        assert.equal(re[fftSize - k], re[k]);
        assert.equal(im[fftSize - k], -im[k]);
      }
      assert.equal(im[0], 0);
      assert.equal(im[fftSize / 2], 0);
    },
  });
  assert.equal(indices.length, stftFrameCount(4000, fftSize, hop));
  indices.forEach((m, i) => assert.equal(m, i));
});

test('spectrum scale and bin position: a sine at a bin centre peaks in that bin', () => {
  const fftSize = 1024, hop = 256, bin = 37;
  const n = 16384;
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = 0.5 * Math.sin((2 * Math.PI * bin * i) / fftSize);
  let windowSum = 0;
  for (let i = 0; i < fftSize; i++) windowSum += Math.sqrt(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / fftSize));
  const middle = Math.floor(stftFrameCount(n, fftSize, hop) / 2);
  let checked = false;
  stftProcess(x, {
    fftSize, hop, synthesize: false,
    onFrame: (re, im, m) => {
      if (m !== middle) return;
      let best = 0, bestMag = 0;
      for (let k = 0; k <= fftSize / 2; k++) {
        const mag = Math.hypot(re[k], im[k]);
        if (mag > bestMag) { bestMag = mag; best = k; }
      }
      assert.equal(best, bin);
      // |X[bin]| = amplitude · Σ window / 2 for a frame fully inside the sine
      assert.ok(Math.abs(bestMag - (0.5 * windowSum) / 2) < 1e-3 * bestMag, `peak magnitude ${bestMag}`);
      checked = true;
    },
  });
  assert.ok(checked);
});

test('editing only bins 0 … fftSize/2 is enough: a brick-wall low-pass keeps the low tone, removes the high one', () => {
  const sr = 44100, fftSize = 2048, hop = 512;
  const n = sr;
  const low = new Float32Array(n), high = new Float32Array(n), x = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    low[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / sr);
    high[i] = 0.3 * Math.sin((2 * Math.PI * 9000 * i) / sr);
    x[i] = low[i] + high[i];
  }
  const cutBin = Math.round((3000 / sr) * fftSize);
  const y = stftProcess(x, {
    fftSize, hop,
    onFrame: (re, im) => {
      for (let k = cutBin; k <= fftSize / 2; k++) { re[k] = 0; im[k] = 0; } // upper mirror half left alone
    },
  });
  // Away from the edges the result is the low tone alone (window side lobes leave ~1e-4).
  const err = maxError(y, low, fftSize, n - fftSize);
  assert.ok(err < 2e-3, `residual ${err}`);
  for (let i = 0; i < n; i++) if (Number.isNaN(y[i])) assert.fail('NaN in output');
});

test('synthesize: false analyses every frame and returns null', () => {
  const x = whiteNoise(7000, 7);
  let frames = 0;
  const out = stftProcess(x, { fftSize: 512, hop: 128, synthesize: false, onFrame: () => frames++ });
  assert.equal(out, null);
  assert.equal(frames, stftFrameCount(7000, 512, 128));
});

test('stftFrameCount: every sample is covered by all the frames that overlap it', () => {
  assert.equal(stftFrameCount(0, 2048, 512), 0);
  assert.equal(stftFrameCount(1, 2048, 512), 4);
  assert.equal(stftFrameCount(512, 2048, 512), 4);
  assert.equal(stftFrameCount(513, 2048, 512), 5);
  assert.equal(stftFrameCount(44100, 2048, 512), Math.ceil((44100 + 1536) / 512));
});

test('onProgress: at most ~50 calls, increasing, ends at 1', () => {
  const x = whiteNoise(200000, 8);
  const seen = [];
  stftProcess(x, { fftSize: 512, hop: 128, onProgress: (f) => seen.push(f) });
  assert.ok(seen.length >= 10 && seen.length <= 51, `calls: ${seen.length}`);
  for (let i = 1; i < seen.length; i++) assert.ok(seen[i] > seen[i - 1]);
  assert.equal(seen[seen.length - 1], 1);
  const short = [];
  stftProcess(new Float32Array(0), { onProgress: (f) => short.push(f) });
  assert.deepEqual(short, [1]);
});

test('Float64 input is accepted; a NaN written by the callback never reaches the output', () => {
  const x = Float64Array.from(whiteNoise(3000, 9));
  const y = stftProcess(x, { fftSize: 256, hop: 64 });
  assert.ok(y instanceof Float32Array);
  assert.ok(maxError(x, y) < 5e-7);
  const z = stftProcess(x, { fftSize: 256, hop: 64, onFrame: (re, im, m) => { if (m === 10) re[5] = NaN; } });
  assert.ok(z.every((v) => !Number.isNaN(v)));
});

test('invalid options are rejected', () => {
  const x = new Float32Array(100);
  assert.throws(() => stftProcess(x, { fftSize: 1000 }), RangeError);
  assert.throws(() => stftProcess(x, { fftSize: 1 }), RangeError);
  assert.throws(() => stftProcess(x, { fftSize: 1024, hop: 0 }), RangeError);
  assert.throws(() => stftProcess(x, { fftSize: 1024, hop: 513 }), RangeError);
  assert.throws(() => stftProcess(x, { fftSize: 1024, hop: 100.5 }), RangeError);
});
