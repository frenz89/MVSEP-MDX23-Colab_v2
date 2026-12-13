// Small numeric helpers shared by every DSP module.
// Pure functions, no DOM, no Web Audio; safe to import in the page, a worker, a worklet or Node.

/**
 * Decibels → linear amplitude gain. -Infinity (and NaN) map to 0.
 * @param {number} db
 * @returns {number}
 */
export function dbToGain(db) {
  if (!(db > -Infinity)) return 0; // -Infinity or NaN
  return Math.pow(10, db / 20);
}

/**
 * Linear amplitude gain → decibels. 0 (and NaN) map to -Infinity; the sign is ignored.
 * @param {number} gain
 * @returns {number}
 */
export function gainToDb(gain) {
  const a = Math.abs(gain);
  return a > 0 ? 20 * Math.log10(a) : -Infinity;
}

/**
 * Clamp x into [lo, hi]. NaN maps to lo so a bad value can never propagate into audio.
 */
export function clamp(x, lo, hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x === x ? x : lo;
}

/** Linear interpolation: a at t = 0, b at t = 1 (t is not clamped). */
export function lerp(a, b, t) {
  return a + (b - a) * t;
}

/** Smallest power of two ≥ n (1 for n ≤ 1). */
export function nextPow2(n) {
  let p = 1;
  while (p < n) p *= 2;
  return p;
}

/** True when n is a positive integer power of two. */
export function isPow2(n) {
  if (!Number.isInteger(n) || n < 1) return false;
  while (n > 1) {
    if (n % 2 !== 0) return false;
    n /= 2;
  }
  return true;
}

/**
 * Deterministic pseudo-random generator (mulberry32).
 * Returns a function producing uniform doubles in [0, 1) with 32 bits of resolution; the same
 * seed always gives the same sequence on every platform (only 32-bit integer maths is used).
 * @param {number} [seed=1] any number; it is truncated to an unsigned 32-bit integer
 * @returns {() => number}
 */
export function seededRandom(seed = 1) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Normalise "audio" arguments: a single typed array becomes a one-channel list, a list is
 * returned as is. Lets every public function accept both a channel and an array of channels.
 * @param {Float32Array|Float32Array[]} audio
 * @returns {ArrayLike<number>[]}
 */
export function asChannels(audio) {
  if (audio == null) return [];
  if (ArrayBuffer.isView(audio)) return [audio];
  if (Array.isArray(audio)) {
    // A plain array of numbers is treated as one channel.
    if (audio.length > 0 && typeof audio[0] === 'number') return [audio];
    return audio;
  }
  throw new TypeError('audio must be a Float32Array or an array of Float32Array channels');
}

/** Length in samples of the longest channel (0 for no channels). */
export function channelLength(channels) {
  let n = 0;
  for (let c = 0; c < channels.length; c++) if (channels[c].length > n) n = channels[c].length;
  return n;
}

/** Deep copy of a channel list as Float32Arrays. */
export function cloneChannels(channels) {
  const out = new Array(channels.length);
  for (let c = 0; c < channels.length; c++) out[c] = Float32Array.from(channels[c]);
  return out;
}

/**
 * Wrap an optional onProgress(frac) callback so that it is called at most `maxCalls` times
 * (plus once with exactly 1 when `done()` is called), with a monotonically increasing value.
 * Usage: const p = progressReporter(onProgress); p(i / n) in the loop; p.done() at the end.
 * @param {((frac:number)=>void)|null|undefined} onProgress
 * @param {number} [maxCalls=50]
 */
export function progressReporter(onProgress, maxCalls = 50) {
  if (typeof onProgress !== 'function') {
    const noop = () => {};
    noop.done = noop;
    return noop;
  }
  const steps = Math.max(1, maxCalls - 1);
  let lastStep = 0;
  let finished = false;
  const report = (frac) => {
    if (finished) return;
    const step = Math.floor(clamp(frac, 0, 1) * steps);
    if (step > lastStep && step < steps) {
      lastStep = step;
      onProgress(step / steps);
    }
  };
  report.done = () => {
    if (finished) return;
    finished = true;
    onProgress(1);
  };
  return report;
}
