// Loudness and peak measurement: ITU-R BS.1770-4 / EBU R128.
//
//  - K-weighting = high-shelf "pre-filter" + RLB high-pass, as two biquads derived for any sample
//    rate from the analogue parameters that reproduce the ITU 48 kHz coefficient table.
//  - Gating: 400 ms blocks every 100 ms (75 % overlap), absolute gate −70 LUFS, relative gate
//    −10 LU below the level of the blocks that pass the absolute gate.
//  - True peak: 4× oversampling with a polyphase FIR interpolator.
//
// Everything returns −Infinity for digital silence and never NaN.

import { asChannels, channelLength } from './util.js';

// Analogue prototype parameters (the widely used fit of the ITU table; at 48 kHz they give the
// BS.1770 coefficients to within 1e-14).
const SHELF_F0 = 1681.974450955533;
const SHELF_GAIN_DB = 3.999843853973347;
const SHELF_Q = 0.7071752369554196;
const SHELF_VB_EXP = 0.4996667741545416;
const HP_F0 = 38.13547087602444;
const HP_Q = 0.5003270373238773;

const ABSOLUTE_GATE_LUFS = -70;
const RELATIVE_GATE_LU = -10;
const LUFS_OFFSET = -0.691;

function highPassA0(sampleRate) {
  const K = Math.tan((Math.PI * HP_F0) / sampleRate);
  return 1 + K / HP_Q + K * K;
}
// The ITU 48 kHz high-pass has numerator exactly [1, −2, 1] with a normalised denominator, i.e. a
// pass-band gain of 1.004995 (+0.043 dB). Keeping that same pass-band gain at every sample rate
// gives "the same frequency response" the recommendation asks for.
const HP_PASSBAND_GAIN = highPassA0(48000);

/**
 * K-weighting filter for a sample rate, as two biquad sections in the format of biquad.js
 * (`{b0,b1,b2,a1,a2}`, a0 = 1): [0] the high-shelf pre-filter, [1] the RLB high-pass.
 * At 48000 Hz these are the coefficients printed in ITU-R BS.1770; from 32 kHz to 192 kHz the
 * response stays within 0.01 dB of the 48 kHz curve up to 10 kHz (lower rates drift: 0.02 dB at
 * 22.05 kHz, 0.2 dB at 8 kHz, because of the bilinear transform).
 * @param {number} sampleRate Hz (≥ 8000)
 * @returns {[{b0:number,b1:number,b2:number,a1:number,a2:number}, {b0:number,b1:number,b2:number,a1:number,a2:number}]}
 */
export function kWeightingCoeffs(sampleRate) {
  if (!(sampleRate >= 8000)) throw new RangeError(`kWeightingCoeffs: unsupported sample rate ${sampleRate}`);

  let K = Math.tan((Math.PI * SHELF_F0) / sampleRate);
  const Vh = Math.pow(10, SHELF_GAIN_DB / 20);
  const Vb = Math.pow(Vh, SHELF_VB_EXP);
  let a0 = 1 + K / SHELF_Q + K * K;
  const shelf = {
    b0: (Vh + (Vb * K) / SHELF_Q + K * K) / a0,
    b1: (2 * (K * K - Vh)) / a0,
    b2: (Vh - (Vb * K) / SHELF_Q + K * K) / a0,
    a1: (2 * (K * K - 1)) / a0,
    a2: (1 - K / SHELF_Q + K * K) / a0,
  };

  K = Math.tan((Math.PI * HP_F0) / sampleRate);
  a0 = 1 + K / HP_Q + K * K;
  const g = HP_PASSBAND_GAIN / a0; // exactly 1 at 48 kHz
  const highpass = {
    b0: g,
    b1: -2 * g,
    b2: g,
    a1: (2 * (K * K - 1)) / a0,
    a2: (1 - K / HP_Q + K * K) / a0,
  };
  return [shelf, highpass];
}

function energyToLufs(e) {
  return e > 0 ? LUFS_OFFSET + 10 * Math.log10(e) : -Infinity;
}

function defaultWeights(channelCount) {
  // BS.1770 channel weights: 1.0 for L, R, C; 1.41 for the surrounds; LFE is excluded.
  if (channelCount === 5) return [1, 1, 1, 1.41, 1.41];
  if (channelCount === 6) return [1, 1, 1, 0, 1.41, 1.41];
  return new Array(channelCount).fill(1);
}

const SHORT_TERM_SUBBLOCKS = 30; // 3 s
const MOMENTARY_SUBBLOCKS = 4; // 400 ms

/**
 * Streaming loudness meter. Feed audio with `process()` in blocks of any size (a 128-sample
 * worklet quantum, or a whole file at once); read `momentary()`, `shortTerm()`, `integrated()`
 * at any time. No allocation happens in `process()` except a rare growth of the block history
 * (8 bytes per 100 ms of audio).
 */
export class LoudnessMeter {
  /**
   * @param {number} sampleRate
   * @param {number} [channelCount=2] a mono signal is one channel (a full-scale 997 Hz sine in
   *        one channel reads −3.01 LUFS, in both channels of a stereo signal 0.00 LUFS)
   * @param {{weights?: number[]}} [options] per-channel power weights (default: BS.1770)
   */
  constructor(sampleRate, channelCount = 2, options = {}) {
    if (!(channelCount >= 1)) throw new RangeError('LoudnessMeter: channelCount must be ≥ 1');
    this.sampleRate = sampleRate;
    this.channelCount = channelCount | 0;
    const [s, h] = kWeightingCoeffs(sampleRate);
    this._sb0 = s.b0; this._sb1 = s.b1; this._sb2 = s.b2; this._sa1 = s.a1; this._sa2 = s.a2;
    this._hb0 = h.b0; this._hb1 = h.b1; this._hb2 = h.b2; this._ha1 = h.a1; this._ha2 = h.a2;
    this._weights = Float64Array.from(options.weights || defaultWeights(this.channelCount));
    this._state = new Float64Array(this.channelCount * 4);
    // 100 ms sub-blocks: four of them make one 400 ms gating block with 75 % overlap.
    this._step = Math.max(1, Math.round(sampleRate / 10));
    this._ring = new Float64Array(SHORT_TERM_SUBBLOCKS);
    this._blocks = new Float64Array(1024);
    this.reset();
  }

  /** Forget everything measured so far (filter state included). */
  reset() {
    this._state.fill(0);
    this._ring.fill(0);
    this._subCount = 0; // completed 100 ms sub-blocks
    this._acc = 0; // weighted sum of squares of the sub-block being filled
    this._accN = 0; // samples in it
    this._total = 0; // weighted sum of squares of everything processed
    this._totalN = 0;
    this._blockCount = 0;
    this._momentaryMaxE = 0;
    this._shortTermMaxE = 0;
    this._integratedCache = -Infinity;
    this._dirty = false;
  }

  /**
   * Consume `n` samples starting at `offset` from each channel.
   * @param {Float32Array[]} channels at least `channelCount` arrays (missing ones count as silence)
   * @param {number} [n] defaults to the length of the first channel
   * @param {number} [offset=0]
   */
  process(channels, n, offset = 0) {
    if (ArrayBuffer.isView(channels)) channels = [channels];
    if (n === undefined) n = channels.length > 0 ? channels[0].length - offset : 0;
    const step = this._step;
    const st = this._state;
    const w = this._weights;
    const sb0 = this._sb0, sb1 = this._sb1, sb2 = this._sb2, sa1 = this._sa1, sa2 = this._sa2;
    const hb0 = this._hb0, hb1 = this._hb1, hb2 = this._hb2, ha1 = this._ha1, ha2 = this._ha2;
    const nch = this.channelCount;
    let pos = offset;
    const end = offset + n;
    while (pos < end) {
      const stop = Math.min(end, pos + (step - this._accN));
      for (let c = 0; c < nch; c++) {
        const x = channels[c];
        if (!x) continue;
        const o = c * 4;
        let z1 = st[o], z2 = st[o + 1], z3 = st[o + 2], z4 = st[o + 3];
        let sum = 0;
        for (let i = pos; i < stop; i++) {
          let xi = x[i];
          if (!(xi - xi === 0)) xi = 0; // NaN / ±Infinity (or reading past the end) count as silence
          const y = sb0 * xi + z1;
          z1 = sb1 * xi - sa1 * y + z2;
          z2 = sb2 * xi - sa2 * y;
          const v = hb0 * y + z3;
          z3 = hb1 * y - ha1 * v + z4;
          z4 = hb2 * y - ha2 * v;
          sum += v * v;
        }
        if (sum < Infinity) {
          this._acc += w[c] * sum;
        } else {
          // Overflow (absurdly large input): drop the segment and restart the filter clean.
          z1 = 0; z2 = 0; z3 = 0; z4 = 0;
        }
        st[o] = z1; st[o + 1] = z2; st[o + 2] = z3; st[o + 3] = z4;
      }
      this._accN += stop - pos;
      pos = stop;
      if (this._accN >= step) this._closeSubBlock();
    }
  }

  _closeSubBlock() {
    const e = this._acc / this._step;
    this._total += this._acc;
    this._totalN += this._step;
    this._ring[this._subCount % SHORT_TERM_SUBBLOCKS] = e;
    this._subCount++;
    this._acc = 0;
    this._accN = 0;
    if (this._subCount >= MOMENTARY_SUBBLOCKS) {
      const be = this._windowEnergy(MOMENTARY_SUBBLOCKS);
      if (this._blockCount === this._blocks.length) {
        const grown = new Float64Array(this._blocks.length * 2);
        grown.set(this._blocks);
        this._blocks = grown;
      }
      this._blocks[this._blockCount++] = be;
      if (be > this._momentaryMaxE) this._momentaryMaxE = be;
      this._dirty = true;
    }
    if (this._subCount >= SHORT_TERM_SUBBLOCKS) {
      const se = this._windowEnergy(SHORT_TERM_SUBBLOCKS);
      if (se > this._shortTermMaxE) this._shortTermMaxE = se;
    }
  }

  // Mean K-weighted power over the last `count` completed sub-blocks (time before the start of
  // the measurement counts as silence).
  _windowEnergy(count) {
    const ring = this._ring;
    const have = Math.min(count, this._subCount);
    let sum = 0;
    for (let i = 1; i <= have; i++) {
      sum += ring[(this._subCount - i) % SHORT_TERM_SUBBLOCKS];
    }
    return sum / count;
  }

  /** Momentary loudness (last 400 ms), LUFS. Updates every 100 ms. */
  momentary() {
    return energyToLufs(this._windowEnergy(MOMENTARY_SUBBLOCKS));
  }

  /** Short-term loudness (last 3 s), LUFS. Updates every 100 ms. */
  shortTerm() {
    return energyToLufs(this._windowEnergy(SHORT_TERM_SUBBLOCKS));
  }

  /** Highest momentary loudness seen since the last reset (complete 400 ms windows only). */
  momentaryMax() {
    return energyToLufs(this._momentaryMaxE);
  }

  /** Highest short-term loudness seen since the last reset (complete 3 s windows only). */
  shortTermMax() {
    return energyToLufs(this._shortTermMaxE);
  }

  /** Number of complete 400 ms gating blocks measured so far. */
  get blockCount() {
    return this._blockCount;
  }

  /**
   * Integrated (programme) loudness since the last reset, LUFS, with the absolute and relative
   * gates. −Infinity until at least one 400 ms block above −70 LUFS has been measured.
   */
  integrated() {
    if (!this._dirty) return this._integratedCache;
    this._dirty = false;
    const blocks = this._blocks;
    const count = this._blockCount;
    const absThreshold = Math.pow(10, (ABSOLUTE_GATE_LUFS - LUFS_OFFSET) / 10);
    let sum = 0, used = 0;
    for (let i = 0; i < count; i++) {
      const e = blocks[i];
      if (e > absThreshold) { sum += e; used++; }
    }
    if (used === 0) return (this._integratedCache = -Infinity);
    // Relative gate: 10 LU below the mean of the absolute-gated blocks (a factor 0.1 in power).
    const relThreshold = (sum / used) * Math.pow(10, RELATIVE_GATE_LU / 10);
    const threshold = Math.max(absThreshold, relThreshold);
    sum = 0; used = 0;
    for (let i = 0; i < count; i++) {
      const e = blocks[i];
      if (e > threshold) { sum += e; used++; }
    }
    this._integratedCache = used > 0 ? energyToLufs(sum / used) : -Infinity;
    return this._integratedCache;
  }
}

// ---------------------------------------------------------------------------------------------
// True peak

const TP_HALF = 12; // taps on each side of the interpolated point
const TP_TAPS = 2 * TP_HALF;
const TP_BETA = 6; // Kaiser window

function besselI0(x) {
  let sum = 1, term = 1;
  for (let k = 1; k < 64; k++) {
    const h = x / (2 * k);
    term *= h * h;
    sum += term;
    if (term < 1e-18 * sum) break;
  }
  return sum;
}

// Kaiser-windowed sinc interpolator for the three points between two samples (¼, ½, ¾).
// phases[p][k] multiplies x[n − TP_HALF + 1 + k] to give the value at n + (p + 1)/4.
// Each phase is normalised to unity DC gain. The 0-phase is the samples themselves, so the true
// peak can never read lower than the sample peak. Interpolation error < 0.02 dB up to 0.42·fs.
function designTruePeakPhases() {
  const phases = [];
  const i0b = besselI0(TP_BETA);
  for (let p = 1; p <= 3; p++) {
    const h = new Float64Array(TP_TAPS);
    let sum = 0;
    for (let k = 0; k < TP_TAPS; k++) {
      const d = k - (TP_HALF - 1) - p / 4; // distance (in samples) from the tap to the point
      const xw = d / TP_HALF;
      const win = Math.abs(xw) < 1 ? besselI0(TP_BETA * Math.sqrt(1 - xw * xw)) / i0b : 0;
      h[k] = (Math.sin(Math.PI * d) / (Math.PI * d)) * win;
      sum += h[k];
    }
    for (let k = 0; k < TP_TAPS; k++) h[k] /= sum;
    phases.push(h);
  }
  return phases;
}

/** The three fractional-phase FIR kernels (Float64Array[3], 24 taps each) of the 4× interpolator. */
export const TRUE_PEAK_PHASES = Object.freeze(designTruePeakPhases());
/** Group delay of the interpolator in input samples (a streaming detector reports this late). */
export const TRUE_PEAK_LATENCY = TP_HALF;

const TP_H1 = TRUE_PEAK_PHASES[0], TP_H2 = TRUE_PEAK_PHASES[1], TP_H3 = TRUE_PEAK_PHASES[2];
// Largest possible ratio between an interpolated value and the surrounding sample peak.
const TP_MAX_GAIN = Math.max(...TRUE_PEAK_PHASES.map((h) => h.reduce((a, v) => a + Math.abs(v), 0)));

// Max |interpolated value| for windows starting at buf[from] … buf[to − 1]; each window uses
// buf[i … i + TP_TAPS − 1]. Returns max(peak, that).
function interpolatedPeak(buf, from, to, peak) {
  const h1 = TP_H1, h2 = TP_H2, h3 = TP_H3;
  for (let i = from; i < to; i++) {
    let s1 = 0, s2 = 0, s3 = 0;
    for (let k = 0; k < TP_TAPS; k++) {
      const v = buf[i + k];
      s1 += v * h1[k];
      s2 += v * h2[k];
      s3 += v * h3[k];
    }
    if (s1 < 0) s1 = -s1;
    if (s2 < 0) s2 = -s2;
    if (s3 < 0) s3 = -s3;
    if (s1 > peak) peak = s1;
    if (s2 > peak) peak = s2;
    if (s3 > peak) peak = s3;
  }
  return peak;
}

function samplePeakOf(x, from, to) {
  let peak = 0;
  for (let i = from; i < to; i++) {
    const v = x[i];
    const a = v < 0 ? -v : v;
    if (a > peak) peak = a; // NaN never compares greater
  }
  return peak;
}

const TP_SKIP_BLOCK = 256;

function truePeakOfChannel(x, peak) {
  const n = x.length;
  if (n === 0) return peak;
  const edge = TP_TAPS; // samples handled through a zero-padded copy at each end
  if (n <= 2 * edge + TP_SKIP_BLOCK) {
    const buf = new Float64Array(n + 2 * TP_TAPS);
    for (let i = 0; i < n; i++) { const v = x[i]; buf[TP_TAPS + i] = v === v ? v : 0; }
    return interpolatedPeak(buf, 0, n + TP_TAPS, peak);
  }
  // Head: interpolation points from before the first sample up to sample `edge`.
  const pad = new Float64Array(3 * TP_TAPS);
  for (let i = 0; i < 2 * TP_TAPS; i++) { const v = x[i]; pad[TP_TAPS + i] = v === v ? v : 0; }
  // window i of `pad` starts at signal index i − TP_TAPS; cover starts −TP_TAPS … −1
  peak = interpolatedPeak(pad, 0, TP_TAPS, peak);
  // Tail: windows starting at n − TP_TAPS + 1 … n − 1 need zeros after the end.
  pad.fill(0);
  for (let i = 0; i < 2 * TP_TAPS; i++) { const v = x[n - 2 * TP_TAPS + i]; pad[i] = v === v ? v : 0; }
  // window i of `pad` starts at signal index n − 2·TP_TAPS + i; cover starts n − TP_TAPS + 1 … n − 1
  peak = interpolatedPeak(pad, TP_TAPS + 1, 2 * TP_TAPS, peak);

  // Interior: windows starting at 0 … n − TP_TAPS, in blocks. A block whose samples are all so
  // small that no interpolated value could exceed the current peak is skipped (exact bound).
  const lastStart = n - TP_TAPS;
  for (let b = 0; b <= lastStart; b += TP_SKIP_BLOCK) {
    const to = Math.min(lastStart + 1, b + TP_SKIP_BLOCK);
    const local = samplePeakOf(x, b, to + TP_TAPS - 1);
    if (!(local * TP_MAX_GAIN > peak)) continue;
    peak = interpolatedPeak(x, b, to, peak);
  }
  return peak;
}

/**
 * True peak in dBTP of a channel list (max over channels), by 4× oversampling.
 * Always ≥ the sample peak; −Infinity for silence.
 * @param {Float32Array[]|Float32Array} channels
 * @returns {number}
 */
export function truePeakDb(channels) {
  const chs = asChannels(channels);
  // Start from the sample peak: it is a lower bound of the true peak and lets most of the
  // quiet material be skipped.
  let peak = 0;
  for (let c = 0; c < chs.length; c++) {
    const p = samplePeakOf(chs[c], 0, chs[c].length);
    if (p > peak) peak = p;
  }
  if (!(peak < Infinity)) return Infinity;
  for (let c = 0; c < chs.length; c++) peak = truePeakOfChannel(chs[c], peak);
  return peak > 0 ? 20 * Math.log10(peak) : -Infinity;
}

/**
 * Sample peak in dBFS of a channel list (max |x| over all channels); −Infinity for silence.
 * @param {Float32Array[]|Float32Array} channels
 * @returns {number}
 */
export function samplePeakDb(channels) {
  const chs = asChannels(channels);
  let peak = 0;
  for (let c = 0; c < chs.length; c++) {
    const p = samplePeakOf(chs[c], 0, chs[c].length);
    if (p > peak) peak = p;
  }
  return peak > 0 ? 20 * Math.log10(peak) : -Infinity;
}

/**
 * Streaming true-peak detector (same interpolator as `truePeakDb`), for live meters.
 * Values are reported TRUE_PEAK_LATENCY samples late; no allocation in `process()` once the
 * internal buffer has grown to the block size in use.
 */
export class TruePeakMeter {
  /** @param {number} [channelCount=2] */
  constructor(channelCount = 2) {
    this.channelCount = Math.max(1, channelCount | 0);
    this._hist = [];
    for (let c = 0; c < this.channelCount; c++) this._hist.push(new Float64Array(TP_TAPS - 1));
    this._buf = new Float64Array(TP_TAPS - 1 + 128);
    this._peak = 0;
  }

  /** Forget the history and the held maximum. */
  reset() {
    for (const h of this._hist) h.fill(0);
    this._peak = 0;
  }

  /**
   * Consume `n` samples starting at `offset` from each channel.
   * @returns {number} linear true peak of this block (max over channels)
   */
  process(channels, n, offset = 0) {
    if (ArrayBuffer.isView(channels)) channels = [channels];
    if (n === undefined) n = channels.length > 0 ? channels[0].length - offset : 0;
    if (!(n > 0)) return 0;
    const H = TP_TAPS - 1;
    if (this._buf.length < H + n) this._buf = new Float64Array(H + n);
    const buf = this._buf;
    let blockPeak = 0;
    for (let c = 0; c < this.channelCount; c++) {
      const x = channels[c];
      const hist = this._hist[c];
      buf.set(hist, 0);
      if (x) {
        for (let i = 0; i < n; i++) {
          const v = x[offset + i];
          const s = v === v ? v : 0;
          buf[H + i] = s;
          const a = s < 0 ? -s : s;
          if (a > blockPeak) blockPeak = a;
        }
      } else {
        buf.fill(0, H, H + n);
      }
      blockPeak = interpolatedPeak(buf, 0, n, blockPeak);
      hist.set(buf.subarray(n, n + H));
    }
    if (blockPeak > this._peak) this._peak = blockPeak;
    return blockPeak;
  }

  /** Highest linear true peak since the last reset. */
  get peak() {
    return this._peak;
  }

  /** Highest true peak since the last reset, dBTP (−Infinity for silence). */
  get peakDb() {
    return this._peak > 0 ? 20 * Math.log10(this._peak) : -Infinity;
  }
}

/**
 * Measure a whole signal.
 *
 * `integrated` follows BS.1770-4 gating. `momentaryMax` / `shortTermMax` are the maxima over
 * complete 400 ms / 3 s windows (stepped by 100 ms). When the signal is shorter than a window,
 * the whole signal is used as that one window (so a short clip still gets a meaningful, ungated
 * value instead of −Infinity); this also applies to `integrated` for signals under 400 ms.
 *
 * @param {Float32Array[]|Float32Array} channels
 * @param {number} sampleRate
 * @returns {{integrated:number, momentaryMax:number, shortTermMax:number, samplePeakDb:number, truePeakDb:number}}
 */
export function measureLoudness(channels, sampleRate) {
  const chs = asChannels(channels);
  const n = channelLength(chs);
  if (chs.length === 0 || n === 0) {
    return { integrated: -Infinity, momentaryMax: -Infinity, shortTermMax: -Infinity, samplePeakDb: -Infinity, truePeakDb: -Infinity };
  }
  const meter = new LoudnessMeter(sampleRate, chs.length);
  // Channels shorter than the longest one are treated as ending in silence.
  let even = true;
  for (let c = 0; c < chs.length; c++) if (chs[c].length !== n) even = false;
  if (even) {
    meter.process(chs, n);
  } else {
    const padded = chs.map((x) => {
      if (x.length === n) return x;
      const y = new Float32Array(n);
      y.set(x);
      return y;
    });
    meter.process(padded, n);
  }

  // Mean K-weighted power of the entire signal, for windows longer than the signal.
  const wholeEnergy = (meter._total + meter._acc) / n;
  const wholeLufs = energyToLufs(wholeEnergy);

  let integrated = meter.integrated();
  let momentaryMax = meter.momentaryMax();
  let shortTermMax = meter.shortTermMax();
  if (meter._subCount < MOMENTARY_SUBBLOCKS) {
    momentaryMax = wholeLufs;
    integrated = wholeLufs > ABSOLUTE_GATE_LUFS ? wholeLufs : -Infinity;
  }
  if (meter._subCount < SHORT_TERM_SUBBLOCKS) shortTermMax = wholeLufs;

  return {
    integrated,
    momentaryMax,
    shortTermMax,
    samplePeakDb: samplePeakDb(chs),
    truePeakDb: truePeakDb(chs),
  };
}
