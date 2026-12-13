import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  dbToGain, gainToDb, clamp, lerp, nextPow2, isPow2, seededRandom,
  asChannels, channelLength, cloneChannels, progressReporter,
} from '../../studio/web/js/dsp/util.js';

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ''} expected ${b} ± ${tol}, got ${a}`);

test('dbToGain: known values and the -Infinity ↔ 0 convention', () => {
  assert.equal(dbToGain(0), 1);
  close(dbToGain(-6), 0.5011872336272722, 1e-15);
  close(dbToGain(6), 1.9952623149688795, 1e-15);
  close(dbToGain(20), 10, 1e-14);
  close(dbToGain(-20), 0.1, 1e-16);
  assert.equal(dbToGain(-Infinity), 0);
  assert.equal(dbToGain(Infinity), Infinity);
  assert.equal(dbToGain(NaN), 0, 'NaN must not propagate into a gain');
});

test('gainToDb: known values, 0 → -Infinity, sign ignored, never NaN', () => {
  assert.equal(gainToDb(1), 0);
  close(gainToDb(0.5), -6.020599913279624, 1e-13);
  close(gainToDb(2), 6.020599913279624, 1e-13);
  close(gainToDb(10), 20, 1e-13);
  assert.equal(gainToDb(0), -Infinity);
  assert.equal(gainToDb(-0), -Infinity);
  close(gainToDb(-0.5), -6.020599913279624, 1e-13, 'negative gain');
  assert.equal(gainToDb(NaN), -Infinity);
  assert.equal(gainToDb(Infinity), Infinity);
});

test('dbToGain and gainToDb are inverse of each other', () => {
  for (const db of [-120, -60, -23, -14, -1, -0.1, 0, 0.1, 3, 12, 24]) {
    close(gainToDb(dbToGain(db)), db, 1e-12, `db ${db}`);
  }
  assert.equal(gainToDb(dbToGain(-Infinity)), -Infinity);
  assert.equal(dbToGain(gainToDb(0)), 0);
});

test('clamp', () => {
  assert.equal(clamp(5, 0, 10), 5);
  assert.equal(clamp(-1, 0, 10), 0);
  assert.equal(clamp(11, 0, 10), 10);
  assert.equal(clamp(-Infinity, -60, 12), -60);
  assert.equal(clamp(Infinity, -60, 12), 12);
  assert.equal(clamp(NaN, -60, 12), -60, 'NaN clamps to the lower bound');
});

test('lerp', () => {
  assert.equal(lerp(2, 4, 0), 2);
  assert.equal(lerp(2, 4, 1), 4);
  assert.equal(lerp(2, 4, 0.5), 3);
  assert.equal(lerp(2, 4, 2), 6, 't is not clamped');
  assert.equal(lerp(-1, 1, 0.25), -0.5);
});

test('nextPow2 and isPow2', () => {
  const cases = [[0, 1], [1, 1], [2, 2], [3, 4], [4, 4], [5, 8], [1000, 1024], [1024, 1024], [1025, 2048], [44100, 65536], [0.5, 1], [-3, 1]];
  for (const [n, want] of cases) assert.equal(nextPow2(n), want, `nextPow2(${n})`);
  for (const n of [1, 2, 4, 1024, 65536, 2 ** 31, 2 ** 40]) assert.equal(isPow2(n), true, `isPow2(${n})`);
  for (const n of [0, -2, 3, 6, 1000, 1.5, NaN, Infinity, 2 ** 31 + 2]) assert.equal(isPow2(n), false, `isPow2(${n})`);
});

test('seededRandom: deterministic, seed-dependent, uniform in [0, 1)', () => {
  const a = seededRandom(42);
  const b = seededRandom(42);
  const c = seededRandom(43);
  let differs = false;
  for (let i = 0; i < 1000; i++) {
    const va = a();
    assert.equal(va, b(), 'same seed, same sequence');
    if (va !== c()) differs = true;
  }
  assert.ok(differs, 'different seeds give different sequences');

  // Pinned values: mulberry32 must not change, saved projects and fixtures depend on it.
  const r = seededRandom(1);
  const first = [r(), r(), r()];
  assert.deepEqual(first, [0.6270739405881613, 0.002735721180215478, 0.5274470399599522]);

  const rnd = seededRandom(7);
  const n = 200000;
  let sum = 0, sumSq = 0, min = 1, max = 0;
  const bins = new Array(10).fill(0);
  for (let i = 0; i < n; i++) {
    const v = rnd();
    sum += v; sumSq += v * v;
    if (v < min) min = v;
    if (v > max) max = v;
    bins[Math.floor(v * 10)]++;
  }
  assert.ok(min >= 0 && max < 1, 'range');
  close(sum / n, 0.5, 0.005, 'mean');
  close(sumSq / n - (sum / n) ** 2, 1 / 12, 0.002, 'variance');
  for (const count of bins) close(count / n, 0.1, 0.005, 'histogram bin');
});

test('seededRandom: default seed and non-integer seeds are usable', () => {
  const a = seededRandom();
  const b = seededRandom(1);
  assert.equal(a(), b());
  const v = seededRandom(3.7)();
  assert.ok(v >= 0 && v < 1);
  assert.equal(seededRandom(-1)(), seededRandom(0xffffffff)());
});

test('asChannels / channelLength / cloneChannels', () => {
  const x = new Float32Array([1, 2, 3]);
  const y = new Float32Array([4, 5]);
  assert.deepEqual(asChannels(x), [x]);
  assert.equal(asChannels([x, y])[1], y);
  assert.deepEqual(asChannels(null), []);
  assert.deepEqual(asChannels([]), []);
  assert.equal(channelLength([x, y]), 3);
  assert.equal(channelLength([]), 0);
  const copy = cloneChannels([x, y]);
  assert.notEqual(copy[0], x);
  assert.deepEqual(Array.from(copy[0]), [1, 2, 3]);
  copy[0][0] = 9;
  assert.equal(x[0], 1, 'clone is independent');
  assert.throws(() => asChannels(5), TypeError);
});

test('progressReporter: at most maxCalls calls, monotonic, ends with exactly 1', () => {
  const seen = [];
  const p = progressReporter((f) => seen.push(f), 50);
  for (let i = 0; i < 100000; i++) p((i + 1) / 100000);
  p.done();
  p.done();
  assert.ok(seen.length <= 50, `called ${seen.length} times`);
  assert.ok(seen.length >= 20);
  for (let i = 1; i < seen.length; i++) assert.ok(seen[i] > seen[i - 1], 'monotonic');
  assert.equal(seen[seen.length - 1], 1);
  assert.equal(seen.filter((v) => v === 1).length, 1);

  // No callback: a harmless no-op.
  const q = progressReporter(undefined);
  q(0.5);
  q.done();
});
