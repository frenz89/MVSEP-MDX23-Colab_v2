// Read-only measurements for the UI: waveform peaks, an averaged band spectrum, RMS and peak.

import { RealFFT, hann } from './fft.js';
import { asChannels, channelLength, isPow2, progressReporter } from './util.js';

/**
 * Min / max envelope for drawing a waveform: one value pair per block of `blockSize` samples,
 * taken over all channels (min of the minima, max of the maxima). The last block may be shorter.
 * @param {Float32Array[]|Float32Array} channels
 * @param {number} [blockSize=256]
 * @returns {{min: Float32Array, max: Float32Array, blockSize: number, length: number}}
 */
export function computePeaks(channels, blockSize = 256) {
  if (!Number.isInteger(blockSize) || blockSize < 1) throw new RangeError('computePeaks: blockSize must be a positive integer');
  const chs = asChannels(channels);
  const length = channelLength(chs);
  const blocks = Math.ceil(length / blockSize);
  const min = new Float32Array(blocks);
  const max = new Float32Array(blocks);
  if (blocks === 0) return { min, max, blockSize, length };
  min.fill(Infinity);
  max.fill(-Infinity);
  for (let c = 0; c < chs.length; c++) {
    const x = chs[c];
    const n = x.length;
    for (let b = 0, start = 0; start < n; b++, start += blockSize) {
      const end = Math.min(n, start + blockSize);
      let lo = min[b], hi = max[b];
      for (let i = start; i < end; i++) {
        const v = x[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      min[b] = lo;
      max[b] = hi;
    }
  }
  // Blocks no channel reached (or holding only NaN) are flat zero.
  for (let b = 0; b < blocks; b++) {
    if (!(min[b] <= max[b])) { min[b] = 0; max[b] = 0; }
  }
  return { min, max, blockSize, length };
}

/**
 * RMS level in dB (10·log10 of the mean square over every sample of every channel).
 * A full-scale sine reads −3.01, a full-scale square wave 0. −Infinity for silence or no samples.
 * @param {Float32Array[]|Float32Array} channels
 * @param {number} [start=0] first sample
 * @param {number} [end] one past the last sample (default: to the end)
 */
export function rmsDb(channels, start = 0, end = Infinity) {
  const chs = asChannels(channels);
  let sum = 0, count = 0;
  for (let c = 0; c < chs.length; c++) {
    const x = chs[c];
    const from = Math.max(0, start | 0);
    const to = Math.min(x.length, end);
    let s = 0;
    for (let i = from; i < to; i++) {
      const v = x[i];
      s += v * v;
    }
    if (to > from) { sum += s; count += to - from; }
  }
  if (!(sum > 0) || count === 0) return -Infinity;
  return 10 * Math.log10(sum / count);
}

/**
 * Sample peak in dBFS (20·log10 of the largest |sample| over all channels); −Infinity for silence.
 * @param {Float32Array[]|Float32Array} channels
 * @param {number} [start=0]
 * @param {number} [end]
 */
export function peakDb(channels, start = 0, end = Infinity) {
  const chs = asChannels(channels);
  let peak = 0;
  for (let c = 0; c < chs.length; c++) {
    const x = chs[c];
    const from = Math.max(0, start | 0);
    const to = Math.min(x.length, end);
    for (let i = from; i < to; i++) {
      const v = x[i];
      const a = v < 0 ? -v : v;
      if (a > peak) peak = a;
    }
  }
  return peak > 0 ? 20 * Math.log10(peak) : -Infinity;
}

/**
 * Long-term average spectrum in fractional-octave bands.
 *
 * Welch estimate (Hann window, 50 % overlap, power averaged over frames and channels), then the
 * power is integrated over bands centred on fMin·2^(k/bandsPerOctave), each one
 * 1/bandsPerOctave octave wide, for every band that lies entirely below Nyquist.
 *
 * Calibration: `db` is the band level in dBFS such that a full-scale sine reads 0 dB in the band
 * that contains it. Because the bands have a constant relative width, pink noise reads flat and
 * white noise rises by 3 dB per octave. Bands narrower than the FFT resolution
 * (sampleRate / fftSize) get the matching fraction of their bin, so the curve stays smooth at
 * the low end; use a larger fftSize for more detail there. −Infinity for silent bands.
 *
 * @param {Float32Array[]|Float32Array} channels
 * @param {number} sampleRate
 * @param {object} [options]
 * @param {number} [options.fftSize=4096] power of two
 * @param {number} [options.bandsPerOctave=6]
 * @param {number} [options.fMin=20] centre of the first band, Hz
 * @param {number} [options.maxFrames=Infinity] analyse at most this many evenly spread frames
 * @param {(frac:number)=>void} [options.onProgress]
 * @returns {{freqs: Float32Array, db: Float32Array}} band centres (Hz) and levels
 */
export function averageSpectrum(channels, sampleRate, options = {}) {
  const { fftSize = 4096, bandsPerOctave = 6, fMin = 20, maxFrames = Infinity, onProgress } = options;
  if (!isPow2(fftSize) || fftSize < 2) throw new RangeError('averageSpectrum: fftSize must be a power of two ≥ 2');
  if (!(sampleRate > 0)) throw new RangeError('averageSpectrum: sampleRate must be > 0');
  if (!(bandsPerOctave > 0) || !(fMin > 0)) throw new RangeError('averageSpectrum: bandsPerOctave and fMin must be > 0');

  const chs = asChannels(channels);
  const N = fftSize;
  const half = N >> 1;
  const nyquist = sampleRate / 2;
  const edgeRatio = Math.pow(2, 1 / (2 * bandsPerOctave));

  let bandCount = 0;
  while (fMin * Math.pow(2, bandCount / bandsPerOctave) * edgeRatio <= nyquist) bandCount++;
  const freqs = new Float32Array(bandCount);
  for (let k = 0; k < bandCount; k++) freqs[k] = fMin * Math.pow(2, k / bandsPerOctave);
  const db = new Float32Array(bandCount).fill(-Infinity);

  const progress = progressReporter(onProgress);
  const power = new Float64Array(half + 1); // Σ |X_k|² / (N·Σw²) over frames and channels
  const frame = new Float64Array(N);
  const re = new Float64Array(half + 1);
  const im = new Float64Array(half + 1);
  const fft = new RealFFT(N);
  const fullWindow = hann(N, true);
  let fullWindowEnergy = 0;
  for (let i = 0; i < N; i++) fullWindowEnergy += fullWindow[i] * fullWindow[i];

  let estimates = 0; // number of (channel, frame) spectra averaged
  let workDone = 0;
  let workTotal = 0;
  for (let c = 0; c < chs.length; c++) workTotal += Math.max(1, chs[c].length);

  for (let c = 0; c < chs.length; c++) {
    const x = chs[c];
    const L = x.length;
    if (L === 0) continue;
    let win = fullWindow;
    let winEnergy = fullWindowEnergy;
    let winLength = N;
    let starts = 1;
    let stride = 0;
    if (L < N) {
      // Short signal: one frame, windowed over its real length and zero-padded.
      win = hann(L, true);
      winLength = L;
      winEnergy = 0;
      for (let i = 0; i < L; i++) winEnergy += win[i] * win[i];
    } else {
      // Frames every N/2, plus one aligned to the end so the tail is not ignored; thinned out
      // evenly when there are more than maxFrames.
      const span = L - N;
      starts = Math.ceil(span / half) + 1;
      if (starts > maxFrames) starts = Math.max(1, Math.floor(maxFrames));
      stride = starts > 1 ? span / (starts - 1) : 0;
    }
    if (!(winEnergy > 0)) continue;
    const scale = 1 / (N * winEnergy);
    for (let f = 0; f < starts; f++) {
      const start = Math.round(f * stride);
      for (let i = 0; i < winLength; i++) {
        const v = x[start + i];
        frame[i] = v === v ? v * win[i] : 0;
      }
      for (let i = winLength; i < N; i++) frame[i] = 0;
      fft.forward(frame, re, im);
      for (let k = 0; k <= half; k++) power[k] += (re[k] * re[k] + im[k] * im[k]) * scale;
      estimates++;
      progress((workDone + ((f + 1) / starts) * L) / workTotal);
    }
    workDone += L;
  }
  progress.done();
  if (estimates === 0) return { freqs, db };

  // One-sided power per bin (the mirrored half is folded in), averaged over the estimates.
  for (let k = 0; k <= half; k++) power[k] *= (k === 0 || k === half ? 1 : 2) / estimates;

  // Integrate the spectrum over each band, treating bin k as a flat density over
  // [(k − ½)·Δf, (k + ½)·Δf].
  const binHz = sampleRate / N;
  for (let b = 0; b < bandCount; b++) {
    const lo = freqs[b] / edgeRatio / binHz + 0.5; // band edges in "bin index + ½" units
    const hi = Math.min(freqs[b] * edgeRatio, nyquist) / binHz + 0.5;
    const kLo = Math.max(0, Math.floor(lo));
    const kHi = Math.min(half, Math.floor(hi));
    let sum = 0;
    for (let k = kLo; k <= kHi; k++) {
      const overlap = Math.min(hi, k + 1) - Math.max(lo, k);
      if (overlap > 0) sum += power[k] * overlap;
    }
    // ×2: a sine of amplitude 1 has mean square ½ and should read 0 dB.
    db[b] = sum > 0 ? 10 * Math.log10(2 * sum) : -Infinity;
  }
  return { freqs, db };
}
