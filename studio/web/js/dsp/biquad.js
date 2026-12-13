// Biquad filters with exactly the Web Audio BiquadFilterNode coefficient formulas, so that a
// response curve drawn from these coefficients is the curve of the native node, and so that
// offline code (clean tools, loudness) and the live graph agree.
//
// Coefficients are normalised (a0 = 1):   H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)

/** @typedef {{b0:number,b1:number,b2:number,a1:number,a2:number}} BiquadCoeffs */

export const BIQUAD_TYPES = Object.freeze([
  'lowpass', 'highpass', 'bandpass', 'notch', 'allpass', 'peaking', 'lowshelf', 'highshelf',
]);

// Divide (rather than multiply by 1/a0) so that equal numerator and denominator terms stay
// bit-identical after normalisation: a peaking/shelf filter with 0 dB gain is then b == a exactly
// and the section is transparent to the last bit.
function norm(b0, b1, b2, a0, a1, a2) {
  return { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 };
}

function constant(gain) {
  return { b0: gain, b1: 0, b2: 0, a1: 0, a2: 0 };
}

/**
 * Coefficients of a Web Audio BiquadFilterNode.
 *
 * Formulas (W3C Web Audio API, "Filters characteristics"), with w0 = 2π·freq/sampleRate,
 * A = 10^(gainDb/40):
 *  - lowpass / highpass: `q` is in **dB** (resonance at the cutoff): alpha = sin(w0) / (2·10^(q/20)).
 *    A 2nd-order Butterworth section is therefore q = 20·log10(Math.SQRT1_2) ≈ −3.01.
 *  - bandpass / notch / allpass / peaking: `q` is the linear Q: alpha = sin(w0) / (2·q).
 *  - lowshelf / highshelf: shelf slope S = 1, `q` is ignored: alpha = sin(w0)/2 · sqrt(2).
 *  - `gainDb` is used by peaking and the shelves only.
 *
 * Degenerate parameters follow the limits a browser uses (freq ≤ 0, freq ≥ Nyquist, q ≤ 0), so
 * the result is always finite and stable.
 *
 * @param {'lowpass'|'highpass'|'bandpass'|'notch'|'allpass'|'peaking'|'lowshelf'|'highshelf'} type
 * @param {number} freq Hz
 * @param {number} q see above
 * @param {number} gainDb dB (peaking / shelves)
 * @param {number} sampleRate Hz
 * @returns {BiquadCoeffs}
 */
export function biquadCoeffs(type, freq, q, gainDb, sampleRate) {
  if (!(sampleRate > 0)) throw new RangeError('biquadCoeffs: sampleRate must be > 0');
  const nyquist = sampleRate / 2;
  // Normalised frequency in [0, 1] (1 = Nyquist); NaN is treated as 0.
  let f = freq / nyquist;
  if (!(f > 0)) f = 0;
  else if (f > 1) f = 1;
  if (q !== q) q = 0;
  if (gainDb !== gainDb) gainDb = 0;

  const w0 = Math.PI * f;
  const cosw = Math.cos(w0);
  const sinw = Math.sin(w0);
  const A = Math.pow(10, gainDb / 40);

  switch (type) {
    case 'lowpass': {
      if (f >= 1) return constant(1); // everything passes
      if (f <= 0) return constant(0); // nothing passes
      const alpha = sinw / (2 * Math.pow(10, q / 20));
      const beta = (1 - cosw) / 2;
      return norm(beta, 2 * beta, beta, 1 + alpha, -2 * cosw, 1 - alpha);
    }
    case 'highpass': {
      if (f >= 1) return constant(0);
      if (f <= 0) return constant(1);
      const alpha = sinw / (2 * Math.pow(10, q / 20));
      const beta = (1 + cosw) / 2;
      return norm(beta, -2 * beta, beta, 1 + alpha, -2 * cosw, 1 - alpha);
    }
    case 'bandpass': {
      if (f <= 0 || f >= 1) return constant(0);
      if (!(q > 0)) return constant(1); // limit for Q → 0
      const alpha = sinw / (2 * q);
      return norm(alpha, 0, -alpha, 1 + alpha, -2 * cosw, 1 - alpha);
    }
    case 'notch': {
      if (f <= 0 || f >= 1) return constant(1);
      if (!(q > 0)) return constant(0); // limit for Q → 0
      const alpha = sinw / (2 * q);
      return norm(1, -2 * cosw, 1, 1 + alpha, -2 * cosw, 1 - alpha);
    }
    case 'allpass': {
      if (f <= 0 || f >= 1) return constant(1);
      if (!(q > 0)) return constant(-1); // limit for Q → 0
      const alpha = sinw / (2 * q);
      return norm(1 - alpha, -2 * cosw, 1 + alpha, 1 + alpha, -2 * cosw, 1 - alpha);
    }
    case 'peaking': {
      if (f <= 0 || f >= 1) return constant(1);
      if (!(q > 0)) return constant(A * A); // limit for Q → 0
      const alpha = sinw / (2 * q);
      return norm(1 + alpha * A, -2 * cosw, 1 - alpha * A, 1 + alpha / A, -2 * cosw, 1 - alpha / A);
    }
    case 'lowshelf': {
      if (f >= 1) return constant(A * A); // the whole band is "low"
      if (f <= 0) return constant(1);
      const alphaS = (sinw / 2) * Math.SQRT2; // S = 1
      const k = 2 * Math.sqrt(A) * alphaS;
      return norm(
        A * (A + 1 - (A - 1) * cosw + k),
        2 * A * (A - 1 - (A + 1) * cosw),
        A * (A + 1 - (A - 1) * cosw - k),
        A + 1 + (A - 1) * cosw + k,
        -2 * (A - 1 + (A + 1) * cosw),
        A + 1 + (A - 1) * cosw - k,
      );
    }
    case 'highshelf': {
      if (f >= 1) return constant(1);
      if (f <= 0) return constant(A * A); // the whole band is "high"
      const alphaS = (sinw / 2) * Math.SQRT2; // S = 1
      const k = 2 * Math.sqrt(A) * alphaS;
      return norm(
        A * (A + 1 + (A - 1) * cosw + k),
        -2 * A * (A - 1 + (A + 1) * cosw),
        A * (A + 1 + (A - 1) * cosw - k),
        A + 1 - (A - 1) * cosw + k,
        2 * (A - 1 - (A + 1) * cosw),
        A + 1 - (A - 1) * cosw - k,
      );
    }
    default:
      throw new RangeError(`biquadCoeffs: unknown filter type "${type}"`);
  }
}

/**
 * Q values (in dB, as lowpass/highpass expect them) of the 2nd-order sections that make a
 * Butterworth (maximally flat, −3.01 dB at the cutoff) low- or high-pass of the given slope.
 * 12 dB/octave → [−3.01]; 24 dB/octave → [2.32, −5.33]. Use the same values for the Q AudioParam
 * of native BiquadFilterNodes so that the live filter and a drawn curve are the same filter.
 * @param {number} slopeDbPerOctave 12, 24, 36 or 48
 * @returns {number[]}
 */
export function butterworthQDb(slopeDbPerOctave) {
  const order = Math.round(slopeDbPerOctave / 6);
  if (order < 2 || order > 8 || order % 2 !== 0 || order * 6 !== slopeDbPerOctave) {
    throw new RangeError(`butterworthQDb: slope must be 12, 24, 36 or 48 dB/octave, got ${slopeDbPerOctave}`);
  }
  const out = [];
  for (let k = 1; k <= order / 2; k++) {
    const q = 1 / (2 * Math.sin(((2 * k - 1) * Math.PI) / (2 * order)));
    out.push(20 * Math.log10(q));
  }
  return out;
}

/**
 * Coefficient list of a Butterworth "cut" filter (Taglia bassi / Taglia alti): one section per
 * 12 dB/octave, to be used with `filterChannels` or `magnitudeDb`.
 * @param {'highpass'|'lowpass'} type
 * @param {number} freq cutoff (−3.01 dB) in Hz
 * @param {number} slopeDbPerOctave 12, 24, 36 or 48
 * @param {number} sampleRate
 * @returns {BiquadCoeffs[]}
 */
export function cutFilterCoeffs(type, freq, slopeDbPerOctave, sampleRate) {
  if (type !== 'highpass' && type !== 'lowpass') throw new RangeError(`cutFilterCoeffs: type must be highpass or lowpass, got "${type}"`);
  return butterworthQDb(slopeDbPerOctave).map((qDb) => biquadCoeffs(type, freq, qDb, 0, sampleRate));
}

/**
 * Magnitude response in dB at the given frequencies.
 * `coeffs` may be one coefficient set or a list (a cascade: the dB values add up), which is what
 * an EQ curve needs. Returns a Float64Array aligned with `freqs`; −Infinity where the response is
 * exactly zero (e.g. the centre of a notch), never NaN.
 * @param {BiquadCoeffs|BiquadCoeffs[]} coeffs
 * @param {ArrayLike<number>} freqs Hz
 * @param {number} sampleRate
 * @returns {Float64Array}
 */
export function magnitudeDb(coeffs, freqs, sampleRate) {
  const list = Array.isArray(coeffs) ? coeffs : [coeffs];
  const n = freqs.length;
  const out = new Float64Array(n);
  const k = (2 * Math.PI) / sampleRate;
  for (let i = 0; i < n; i++) {
    const w = k * freqs[i];
    const c1 = Math.cos(w);
    const s1 = Math.sin(w);
    const c2 = Math.cos(2 * w);
    const s2 = Math.sin(2 * w);
    let db = 0;
    for (let j = 0; j < list.length; j++) {
      const { b0, b1, b2, a1, a2 } = list[j];
      // H(e^{jw}) with z^-1 = cos w − j sin w
      const nr = b0 + b1 * c1 + b2 * c2;
      const ni = -(b1 * s1 + b2 * s2);
      const dr = 1 + a1 * c1 + a2 * c2;
      const di = -(a1 * s1 + a2 * s2);
      const num = nr * nr + ni * ni;
      const den = dr * dr + di * di;
      if (num === den) continue; // exactly transparent (also covers 0/0 → treated as unity)
      db += 10 * Math.log10(num / den);
    }
    out[i] = db === db ? db : -Infinity;
  }
  return out;
}

function checkCoeffs(c) {
  if (!c || !Number.isFinite(c.b0) || !Number.isFinite(c.b1) || !Number.isFinite(c.b2) ||
      !Number.isFinite(c.a1) || !Number.isFinite(c.a2)) {
    throw new TypeError('biquad coefficients must be {b0, b1, b2, a1, a2} with finite numbers (see biquadCoeffs)');
  }
}

// Scratch block for cascades: sections run on a Float64 copy so nothing is rounded to float32
// between the stages of a cascade.
const BLOCK = 8192;

/**
 * One biquad section with independent state per channel (transposed direct form II, Float64
 * state). State persists across calls, so audio can be streamed block by block.
 */
export class Biquad {
  /**
   * @param {BiquadCoeffs} [coeffs] defaults to a pass-through
   * @param {number} [channelCount=2]
   */
  constructor(coeffs = constant(1), channelCount = 2) {
    this.channelCount = Math.max(1, channelCount | 0);
    this._z = new Float64Array(this.channelCount * 2);
    this.b0 = 1; this.b1 = 0; this.b2 = 0; this.a1 = 0; this.a2 = 0;
    this.setCoeffs(coeffs);
  }

  /**
   * Replace the coefficients, keeping the filter state (click-free for small changes).
   * Throws a TypeError for anything that is not five finite numbers, so a wrong argument can
   * never turn into NaN audio.
   */
  setCoeffs(coeffs) {
    checkCoeffs(coeffs);
    this.b0 = coeffs.b0; this.b1 = coeffs.b1; this.b2 = coeffs.b2;
    this.a1 = coeffs.a1; this.a2 = coeffs.a2;
    return this;
  }

  /** Clear the state of every channel. */
  reset() {
    this._z.fill(0);
    return this;
  }

  _ensureChannels(count) {
    if (count > this.channelCount) {
      const z = new Float64Array(count * 2);
      z.set(this._z);
      this._z = z;
      this.channelCount = count;
    }
  }

  /**
   * Filter one channel in place over [start, end), using the state slot `channel`.
   * Works on Float32Array and Float64Array.
   * @returns {ArrayLike<number>} the same array
   */
  processChannelInPlace(x, channel = 0, start = 0, end = x.length) {
    this._ensureChannels(channel + 1);
    const b0 = this.b0, b1 = this.b1, b2 = this.b2, a1 = this.a1, a2 = this.a2;
    const z = this._z;
    const o = channel * 2;
    let z1 = z[o], z2 = z[o + 1];
    for (let i = start; i < end; i++) {
      let xi = x[i];
      if (!(xi - xi === 0)) xi = 0; // NaN / ±Infinity count as silence instead of poisoning the state
      const y = b0 * xi + z1;
      z1 = b1 * xi - a1 * y + z2;
      z2 = b2 * xi - a2 * y;
      x[i] = y;
    }
    // Unstable coefficients must not leave Infinity/NaN behind for the next block.
    if (!(Math.abs(z1) < Infinity) || !(Math.abs(z2) < Infinity)) { z1 = 0; z2 = 0; }
    z[o] = z1; z[o + 1] = z2;
    return x;
  }

  /**
   * Filter a list of channels in place over [start, end); channel c uses state slot c.
   * A single typed array is treated as channel 0.
   * @param {Float32Array[]|Float32Array} channels
   */
  processInPlace(channels, start = 0, end = undefined) {
    if (ArrayBuffer.isView(channels)) {
      this.processChannelInPlace(channels, 0, start, end === undefined ? channels.length : end);
      return channels;
    }
    for (let c = 0; c < channels.length; c++) {
      const x = channels[c];
      this.processChannelInPlace(x, c, start, end === undefined ? x.length : end);
    }
    return channels;
  }
}

/**
 * Run a cascade of biquads over one channel in place (fresh state, Float64 between sections).
 * @param {Float32Array|Float64Array} x
 * @param {BiquadCoeffs[]} list
 */
function cascadeInPlace(x, list) {
  const sections = list.length;
  if (sections === 0) return;
  const n = x.length;
  const state = new Float64Array(sections * 2);
  const buf = new Float64Array(Math.min(BLOCK, n));
  for (let pos = 0; pos < n; pos += BLOCK) {
    const len = Math.min(BLOCK, n - pos);
    for (let i = 0; i < len; i++) {
      const v = x[pos + i];
      buf[i] = v - v === 0 ? v : 0; // NaN / ±Infinity count as silence
    }
    for (let s = 0; s < sections; s++) {
      const { b0, b1, b2, a1, a2 } = list[s];
      let z1 = state[2 * s], z2 = state[2 * s + 1];
      for (let i = 0; i < len; i++) {
        const xi = buf[i];
        const y = b0 * xi + z1;
        z1 = b1 * xi - a1 * y + z2;
        z2 = b2 * xi - a2 * y;
        buf[i] = y;
      }
      if (!(Math.abs(z1) < Infinity) || !(Math.abs(z2) < Infinity)) { z1 = 0; z2 = 0; }
      state[2 * s] = z1; state[2 * s + 1] = z2;
    }
    for (let i = 0; i < len; i++) {
      const y = buf[i];
      x[pos + i] = y === y ? y : 0;
    }
  }
}

/**
 * Filter every channel through a cascade of biquads, in place, starting from zero state.
 * @param {Float32Array[]} channels
 * @param {BiquadCoeffs[]|BiquadCoeffs} coeffsList
 * @returns {Float32Array[]} the same arrays
 */
export function filterChannelsInPlace(channels, coeffsList) {
  const list = Array.isArray(coeffsList) ? coeffsList : [coeffsList];
  list.forEach(checkCoeffs);
  for (let c = 0; c < channels.length; c++) cascadeInPlace(channels[c], list);
  return channels;
}

/**
 * Filter every channel through a cascade of biquads (zero initial state) and return new
 * Float32Arrays; the input is not modified.
 * @param {Float32Array[]} channels
 * @param {BiquadCoeffs[]|BiquadCoeffs} coeffsList sections applied in order
 * @returns {Float32Array[]}
 */
export function filterChannels(channels, coeffsList) {
  const list = Array.isArray(coeffsList) ? coeffsList : [coeffsList];
  list.forEach(checkCoeffs);
  const out = new Array(channels.length);
  for (let c = 0; c < channels.length; c++) {
    const y = Float32Array.from(channels[c]);
    cascadeInPlace(y, list);
    out[c] = y;
  }
  return out;
}
