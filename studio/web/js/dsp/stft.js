// Short-time Fourier transform processing: analysis → user callback on each spectrum →
// synthesis by weighted overlap-add. Square-root Hann windows on both sides and division by the
// exact sum of the window products make an untouched spectrum come back as the input signal,
// including the first and last samples (the signal is implicitly zero-padded by fftSize − hop on
// both sides so that every sample is covered by all the frames that overlap it).

import { RealFFT, hann } from './fft.js';
import { isPow2, progressReporter } from './util.js';

/**
 * Number of frames `stftProcess` produces for a signal of `length` samples.
 * Frame m covers signal samples [m·hop − (fftSize − hop), m·hop + hop).
 */
export function stftFrameCount(length, fftSize, hop) {
  if (!(length > 0)) return 0;
  return Math.ceil((length + fftSize - hop) / hop);
}

/**
 * Process one channel frame by frame in the frequency domain.
 *
 * For each frame the callback receives the complex spectrum of the windowed frame as two
 * Float64Arrays of length fftSize (unnormalised forward DFT: a full-scale sine reaches about
 * 0.32·fftSize in its bin) and may modify them in place. Only bins 0…fftSize/2 need to be
 * edited: the upper half is rebuilt from them by Hermitian symmetry before the inverse
 * transform, so the output is always real. The arrays are reused between frames — copy what you
 * need to keep.
 *
 * @param {Float32Array|Float64Array} signal one channel
 * @param {object} [options]
 * @param {number} [options.fftSize=2048] power of two ≥ 2
 * @param {number} [options.hop=fftSize/4] 1 … fftSize/2
 * @param {(re:Float64Array, im:Float64Array, frameIndex:number)=>void} [options.onFrame]
 * @param {(frac:number)=>void} [options.onProgress] called at most ~50 times
 * @param {boolean} [options.synthesize=true] false = analysis only (no inverse transform, returns
 *        null); use it for a first pass that only gathers statistics.
 * @returns {Float32Array|null} processed signal, same length as the input
 */
export function stftProcess(signal, options = {}) {
  const fftSize = options.fftSize === undefined ? 2048 : options.fftSize;
  const hop = options.hop === undefined ? Math.max(1, fftSize >> 2) : options.hop;
  const { onFrame, onProgress } = options;
  const synthesize = options.synthesize !== false;

  if (!isPow2(fftSize) || fftSize < 2) {
    throw new RangeError(`stftProcess: fftSize must be a power of two ≥ 2, got ${fftSize}`);
  }
  if (!Number.isInteger(hop) || hop < 1 || hop > fftSize / 2) {
    throw new RangeError(`stftProcess: hop must be an integer in 1…fftSize/2, got ${hop}`);
  }

  const N = fftSize;
  const L = signal.length;
  const out = synthesize ? new Float32Array(L) : null;
  const progress = progressReporter(onProgress);
  if (L === 0) {
    progress.done();
    return out;
  }

  // Analysis and synthesis windows are both sqrt(Hann); their product is a Hann window.
  const win = hann(N, true);
  for (let i = 0; i < N; i++) win[i] = Math.sqrt(win[i]);

  // Overlap-add normalisation. A sample at position i (< hop) of the current frame also lies at
  // positions i + hop, i + 2·hop, … of the previous frames, so the total weight it receives is
  // the sum of win² over those positions. It only depends on i, and it is constant when the hop
  // divides the window in the usual way (1 for hop = N/2, 2 for hop = N/4).
  const invNorm = new Float64Array(hop);
  for (let i = 0; i < hop; i++) {
    let s = 0;
    for (let p = i; p < N; p += hop) s += win[p] * win[p];
    invNorm[i] = 1 / s; // s > 0 because hop ≤ N/2 guarantees at least two taps, not both zero
  }

  const fft = new RealFFT(N);
  const frame = new Float64Array(N); // windowed time-domain frame (input, then output)
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  const acc = synthesize ? new Float64Array(N) : null; // overlap-add buffer for the current frame span
  const pad = N - hop;
  const frames = stftFrameCount(L, N, hop);
  const half = N >> 1;

  for (let m = 0; m < frames; m++) {
    const start = m * hop - pad; // signal index of the first sample of this frame
    const lo = start < 0 ? -start : 0;
    const hi = Math.min(N, L - start);
    for (let i = 0; i < lo; i++) frame[i] = 0;
    for (let i = lo; i < hi; i++) frame[i] = signal[start + i] * win[i];
    for (let i = hi; i < N; i++) frame[i] = 0;

    // Bins 0…N/2 come from the real transform; the mirror half is filled in so that the
    // callback sees a complete spectrum.
    fft.forward(frame, re, im);
    if (onFrame) {
      for (let k = 1; k < half; k++) {
        re[N - k] = re[k];
        im[N - k] = -im[k];
      }
      onFrame(re, im, m);
    }

    if (synthesize) {
      fft.inverse(re, im, frame); // uses bins 0…N/2 only → Hermitian by construction
      for (let i = 0; i < N; i++) acc[i] += frame[i] * win[i];

      // The first `hop` samples of the buffer have now received every contribution.
      const from = start < 0 ? -start : 0;
      const to = Math.min(hop, L - start);
      for (let i = from; i < to; i++) {
        const v = acc[i] * invNorm[i];
        out[start + i] = v === v ? v : 0; // a NaN written by a callback must not reach the audio
      }
      acc.copyWithin(0, hop);
      acc.fill(0, N - hop);
    }
    progress((m + 1) / frames);
  }
  progress.done();
  return out;
}
