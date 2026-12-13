// Fast Fourier transforms.
//  - FFT:     complex, in place on separate real/imaginary arrays (radix-2 sizes; the kernel is an
//             iterative radix-4 Cooley–Tukey with precomputed bit-reversal and twiddle tables).
//  - RealFFT: real input ↔ half spectrum, computed with one complex FFT of half the size.
// Arrays can be Float64Array (reference precision) or Float32Array.

import { isPow2 } from './util.js';

export class FFT {
  /**
   * @param {number} n transform size, a power of two (1, 2, 4, … 65536 and beyond)
   */
  constructor(n) {
    if (!isPow2(n)) throw new RangeError(`FFT size must be a power of two, got ${n}`);
    this.n = n;
    this.size = n;
    const bits = Math.round(Math.log2(n));
    this._oddLog2 = (bits & 1) === 1;

    // Pairs (i, j) with j = bitreverse(i) > i, flattened; swapping them reorders the input.
    const pairs = [];
    for (let i = 0; i < n; i++) {
      let j = 0;
      for (let b = 0, v = i; b < bits; b++, v >>>= 1) j = (j << 1) | (v & 1);
      if (j > i) pairs.push(i, j);
    }
    this._swaps = Uint32Array.from(pairs);

    // Twiddles exp(−2πi·k/n) for k < 3n/4 (the radix-4 butterfly needs w, w² and w³), each
    // computed directly (no recurrence, so no error build-up).
    const count = Math.max(1, (3 * n) >> 2);
    this._cos = new Float64Array(count);
    this._sin = new Float64Array(count);
    for (let k = 0; k < count; k++) {
      const a = (2 * Math.PI * k) / n;
      this._cos[k] = Math.cos(a);
      this._sin[k] = -Math.sin(a);
    }
  }

  /**
   * Forward DFT in place: X[k] = Σ x[t]·exp(−2πi·k·t/n). No scaling.
   * @param {Float64Array|Float32Array} re
   * @param {Float64Array|Float32Array} im
   */
  forward(re, im) {
    this._check(re, im);
    this._transform(re, im);
  }

  /**
   * Inverse DFT in place, scaled by 1/n so that inverse(forward(x)) == x.
   * @param {Float64Array|Float32Array} re
   * @param {Float64Array|Float32Array} im
   */
  inverse(re, im) {
    this._check(re, im);
    // IDFT(x) = swap(DFT(swap(x))) / n, where swap exchanges real and imaginary parts.
    this._transform(im, re);
    const n = this.n;
    const s = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= s;
      im[i] *= s;
    }
  }

  _check(re, im) {
    if (re.length !== this.n || im.length !== this.n) {
      throw new RangeError(`FFT(${this.n}): re and im must both have length ${this.n}`);
    }
  }

  // Unscaled forward transform. After the bit-reversal permutation, a block of 4q points holds
  // the DFTs of the four decimated sub-sequences in the order 0, 2, 1, 3; one radix-4 pass
  // combines them:  X[j + m·q] = a + (−i)^m·w^j·b + (−1)^m·w^2j·c + (i)^m·w^3j·d.
  _transform(re, im) {
    const n = this.n;
    if (n === 1) return;
    const swaps = this._swaps;
    for (let s = 0; s < swaps.length; s += 2) {
      const i = swaps[s], j = swaps[s + 1];
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }

    let q; // size of the sub-transforms already completed
    if (this._oddLog2) {
      // One radix-2 pass (twiddle 1) so that the remaining number of stages is even.
      for (let i = 0; i < n; i += 2) {
        const ar = re[i], ai = im[i];
        const br = re[i + 1], bi = im[i + 1];
        re[i] = ar + br; im[i] = ai + bi;
        re[i + 1] = ar - br; im[i + 1] = ai - bi;
      }
      q = 2;
    } else {
      // First radix-4 pass: all twiddles are 1.
      for (let i = 0; i < n; i += 4) {
        const ar = re[i], ai = im[i];
        const cr = re[i + 1], ci = im[i + 1];
        const br = re[i + 2], bi = im[i + 2];
        const dr = re[i + 3], di = im[i + 3];
        const t0r = ar + cr, t0i = ai + ci;
        const t1r = ar - cr, t1i = ai - ci;
        const t2r = br + dr, t2i = bi + di;
        const t3r = br - dr, t3i = bi - di;
        re[i] = t0r + t2r; im[i] = t0i + t2i;
        re[i + 1] = t1r + t3i; im[i + 1] = t1i - t3r;
        re[i + 2] = t0r - t2r; im[i + 2] = t0i - t2i;
        re[i + 3] = t1r - t3i; im[i + 3] = t1i + t3r;
      }
      q = 4;
    }

    const cos = this._cos, sin = this._sin;
    for (; q < n; q <<= 2) {
      const block = q << 2;
      const step = n / block;
      for (let i = 0; i < n; i += block) {
        for (let j = 0, k = 0; j < q; j++, k += step) {
          const i0 = i + j, i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;
          const w1r = cos[k], w1i = sin[k];
          const w2r = cos[2 * k], w2i = sin[2 * k];
          const w3r = cos[3 * k], w3i = sin[3 * k];
          const ar = re[i0], ai = im[i0];
          let xr = re[i1], xi = im[i1];
          const cr = xr * w2r - xi * w2i, ci = xr * w2i + xi * w2r;
          xr = re[i2]; xi = im[i2];
          const br = xr * w1r - xi * w1i, bi = xr * w1i + xi * w1r;
          xr = re[i3]; xi = im[i3];
          const dr = xr * w3r - xi * w3i, di = xr * w3i + xi * w3r;
          const t0r = ar + cr, t0i = ai + ci;
          const t1r = ar - cr, t1i = ai - ci;
          const t2r = br + dr, t2i = bi + di;
          const t3r = br - dr, t3i = bi - di;
          re[i0] = t0r + t2r; im[i0] = t0i + t2i;
          re[i1] = t1r + t3i; im[i1] = t1i - t3r;
          re[i2] = t0r - t2r; im[i2] = t0i - t2i;
          re[i3] = t1r - t3i; im[i3] = t1i + t3r;
        }
      }
    }
  }
}

/**
 * FFT of a real signal of length n (power of two ≥ 2) to its half spectrum (bins 0…n/2) and
 * back, at about half the cost of the complex transform.
 */
export class RealFFT {
  /** @param {number} n real transform size, a power of two ≥ 2 */
  constructor(n) {
    if (!isPow2(n) || n < 2) throw new RangeError(`RealFFT size must be a power of two ≥ 2, got ${n}`);
    this.n = n;
    this.size = n;
    const m = n >> 1;
    this._m = m;
    this._fft = new FFT(m);
    this._zr = new Float64Array(m);
    this._zi = new Float64Array(m);
    // exp(−2πi·k/n) for k = 0…n/2
    this._tr = new Float64Array(m + 1);
    this._ti = new Float64Array(m + 1);
    for (let k = 0; k <= m; k++) {
      const a = (2 * Math.PI * k) / n;
      this._tr[k] = Math.cos(a);
      this._ti[k] = -Math.sin(a);
    }
  }

  /**
   * Forward transform: X[k] = Σ x[t]·exp(−2πi·k·t/n) for k = 0…n/2 (no scaling).
   * @param {ArrayLike<number>} x real input, length n (not modified)
   * @param {Float64Array|Float32Array} re output, length ≥ n/2 + 1
   * @param {Float64Array|Float32Array} im output, length ≥ n/2 + 1
   */
  forward(x, re, im) {
    const m = this._m, zr = this._zr, zi = this._zi;
    if (x.length < this.n || re.length < m + 1 || im.length < m + 1) {
      throw new RangeError(`RealFFT(${this.n}): need x of length n and re/im of length ≥ n/2 + 1`);
    }
    // z[t] = x[2t] + i·x[2t+1]; its DFT Z holds the DFTs of the even (E) and odd (O) samples:
    // E[k] = (Z[k] + conj(Z[m−k]))/2, O[k] = (Z[k] − conj(Z[m−k]))/(2i), X[k] = E[k] + w^k·O[k].
    for (let t = 0, s = 0; t < m; t++, s += 2) {
      zr[t] = x[s];
      zi[t] = x[s + 1];
    }
    this._fft._transform(zr, zi);
    const tr = this._tr, ti = this._ti;
    for (let k = 0; k <= m; k++) {
      const p = k === m ? 0 : k;
      const r = k === 0 ? 0 : m - k;
      const a = zr[p], b = zi[p], c = zr[r], d = zi[r];
      const er = 0.5 * (a + c), ei = 0.5 * (b - d);
      const or = 0.5 * (b + d), oi = -0.5 * (a - c);
      const wr = tr[k], wi = ti[k];
      re[k] = er + wr * or - wi * oi;
      im[k] = ei + wr * oi + wi * or;
    }
    im[0] = 0;
    im[m] = 0;
  }

  /**
   * Inverse transform from the half spectrum (bins 0…n/2; the other half is implied by
   * Hermitian symmetry) to n real samples, scaled by 1/n so that inverse(forward(x)) == x.
   * The imaginary parts of bins 0 and n/2 are ignored (they must be 0 for a real signal).
   * @param {ArrayLike<number>} re length ≥ n/2 + 1 (not modified)
   * @param {ArrayLike<number>} im length ≥ n/2 + 1 (not modified)
   * @param {Float64Array|Float32Array} x output, length n
   */
  inverse(re, im, x) {
    const m = this._m, zr = this._zr, zi = this._zi;
    if (x.length < this.n || re.length < m + 1 || im.length < m + 1) {
      throw new RangeError(`RealFFT(${this.n}): need x of length n and re/im of length ≥ n/2 + 1`);
    }
    const tr = this._tr, ti = this._ti;
    // E[k] = (X[k] + conj(X[m−k]))/2, O[k] = conj(w^k)·(X[k] − conj(X[m−k]))/2, Z[k] = E[k] + i·O[k].
    for (let k = 0; k < m; k++) {
      const r = m - k;
      const a = re[k], b = k === 0 ? 0 : im[k];
      const c = re[r], d = r === m ? 0 : im[r];
      const er = 0.5 * (a + c), ei = 0.5 * (b - d);
      const dr = 0.5 * (a - c), di = 0.5 * (b + d);
      const wr = tr[k], wi = -ti[k]; // conj(w^k)
      const or = dr * wr - di * wi, oi = dr * wi + di * wr;
      zr[k] = er - oi;
      zi[k] = ei + or;
    }
    // Inverse complex transform via the swap identity, then de-interleave.
    this._fft._transform(zi, zr);
    const s = 1 / m;
    for (let t = 0, o = 0; t < m; t++, o += 2) {
      x[o] = zr[t] * s;
      x[o + 1] = zi[t] * s;
    }
  }
}

/**
 * Hann window of length n as a Float64Array.
 * periodic = true (default): w[i] = 0.5 − 0.5·cos(2πi/n) — the DFT-even window used for STFT
 * (overlap-adds to a constant). periodic = false: the symmetric window, denominator n − 1.
 * @param {number} n
 * @param {boolean} [periodic=true]
 * @returns {Float64Array}
 */
export function hann(n, periodic = true) {
  const w = new Float64Array(Math.max(0, n));
  if (n === 1) {
    w[0] = 1;
    return w;
  }
  const d = periodic ? n : n - 1;
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / d);
  return w;
}
