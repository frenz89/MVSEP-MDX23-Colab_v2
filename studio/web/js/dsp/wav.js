// WAV (RIFF) encoder and decoder. Pure ArrayBuffer in / out, so the same code serves the
// browser download, the upload to the server and the Node tests.
//
// Integer scaling convention: a sample value v maps to round(v · 2^(bits−1)), clipped to the
// integer range, and decodes as integer / 2^(bits−1). Audio that came from an integer file
// therefore survives a decode → encode round trip bit-exactly.

import { seededRandom } from './util.js';

const WAVE_FORMAT_PCM = 1;
const WAVE_FORMAT_IEEE_FLOAT = 3;
const WAVE_FORMAT_EXTENSIBLE = 0xfffe;
const DEFAULT_DITHER_SEED = 0x5eed1234;

function writeAscii(view, offset, text) {
  for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
}

/**
 * Encode audio as a WAV file.
 *
 *  - bitDepth 16 / 24 / 32 with float = false → integer PCM. Values outside [−1, 1] are clipped
 *    (never wrapped); +1.0 becomes the largest positive integer. Rounding is to nearest, ties to
 *    even (no DC bias).
 *  - bitDepth 16 with dither = true (default) adds TPDF dither of ±1 LSB before rounding; the
 *    noise is generated from `seed`, so the same input and seed always give the same file.
 *    Dither is not applied to 24/32-bit output (their quantisation noise is inaudible).
 *  - bitDepth 32 with float = true → IEEE float, values written as they are (no clipping).
 *  - NaN samples are written as 0, ±Infinity as ±full scale.
 *
 * @param {Float32Array[]|Float32Array} channels one array per channel (a single array = mono)
 * @param {number} sampleRate
 * @param {{bitDepth?: 16|24|32, float?: boolean, dither?: boolean, seed?: number}} [options]
 * @returns {ArrayBuffer}
 */
export function encodeWav(channels, sampleRate, options = {}) {
  const chs = ArrayBuffer.isView(channels) ? [channels] : channels;
  const { bitDepth = 16, float = false, dither = true, seed = DEFAULT_DITHER_SEED } = options;
  if (!Array.isArray(chs) || chs.length < 1) throw new RangeError('encodeWav: at least one channel is required');
  if (chs.length > 65535) throw new RangeError('encodeWav: too many channels');
  if (!(sampleRate > 0) || !Number.isFinite(sampleRate)) throw new RangeError('encodeWav: invalid sample rate');
  if (float && bitDepth !== 32) throw new RangeError('encodeWav: float output requires bitDepth 32');
  if (bitDepth !== 16 && bitDepth !== 24 && bitDepth !== 32) {
    throw new RangeError(`encodeWav: unsupported bit depth ${bitDepth} (use 16, 24 or 32)`);
  }

  const nch = chs.length;
  let frames = 0;
  for (let c = 0; c < nch; c++) if (chs[c].length > frames) frames = chs[c].length;
  const bytesPerSample = bitDepth >> 3;
  const blockAlign = nch * bytesPerSample;
  const dataSize = frames * blockAlign;
  const padByte = dataSize & 1;
  // Non-PCM formats carry the 18-byte fmt chunk (cbSize = 0) and a "fact" chunk.
  const fmtSize = float ? 18 : 16;
  const headerSize = 12 + 8 + fmtSize + (float ? 12 : 0) + 8;
  const totalSize = headerSize + dataSize + padByte;
  if (totalSize - 8 > 0xffffffff) throw new RangeError('encodeWav: audio too long for a WAV file (4 GB limit)');

  const buffer = new ArrayBuffer(totalSize);
  const view = new DataView(buffer);
  let o = 0;
  writeAscii(view, o, 'RIFF'); o += 4;
  view.setUint32(o, totalSize - 8, true); o += 4;
  writeAscii(view, o, 'WAVE'); o += 4;
  writeAscii(view, o, 'fmt '); o += 4;
  view.setUint32(o, fmtSize, true); o += 4;
  view.setUint16(o, float ? WAVE_FORMAT_IEEE_FLOAT : WAVE_FORMAT_PCM, true); o += 2;
  view.setUint16(o, nch, true); o += 2;
  view.setUint32(o, Math.round(sampleRate), true); o += 4;
  view.setUint32(o, Math.round(sampleRate) * blockAlign, true); o += 4;
  view.setUint16(o, blockAlign, true); o += 2;
  view.setUint16(o, bitDepth, true); o += 2;
  if (float) {
    view.setUint16(o, 0, true); o += 2; // cbSize
    writeAscii(view, o, 'fact'); o += 4;
    view.setUint32(o, 4, true); o += 4;
    view.setUint32(o, frames, true); o += 4;
  }
  writeAscii(view, o, 'data'); o += 4;
  view.setUint32(o, dataSize, true); o += 4;

  if (float) {
    for (let c = 0; c < nch; c++) {
      const x = chs[c];
      const len = x.length;
      let p = o + c * 4;
      for (let i = 0; i < len; i++, p += blockAlign) {
        let v = x[i];
        if (!(v - v === 0)) v = v !== v ? 0 : v > 0 ? 1 : -1; // NaN → 0, ±Infinity → ±1
        view.setFloat32(p, v, true);
      }
    }
    return buffer;
  }

  if (bitDepth === 16) {
    if (dither) {
      // One generator, consumed frame by frame and channel by channel: the two channels get
      // independent noise and the result does not depend on how the caller splits the work.
      const rand = seededRandom(seed);
      let p = o;
      for (let i = 0; i < frames; i++) {
        for (let c = 0; c < nch; c++, p += 2) {
          const x = chs[c];
          let v = i < x.length ? x[i] : 0;
          if (v !== v) v = 0;
          // TPDF: difference of two uniform variables → triangular on (−1, 1) LSB.
          v = v * 32768 + (rand() - rand());
          let r = Math.round(v);
          if (r > 32767) r = 32767;
          else if (r < -32768) r = -32768;
          view.setInt16(p, r, true);
        }
      }
    } else {
      for (let c = 0; c < nch; c++) {
        const x = chs[c];
        const len = x.length;
        let p = o + c * 2;
        for (let i = 0; i < len; i++, p += blockAlign) {
          view.setInt16(p, quantise(x[i], 32768, 32767), true);
        }
      }
    }
    return buffer;
  }

  if (bitDepth === 24) {
    const bytes = new Uint8Array(buffer);
    for (let c = 0; c < nch; c++) {
      const x = chs[c];
      const len = x.length;
      let p = o + c * 3;
      for (let i = 0; i < len; i++, p += blockAlign) {
        const r = quantise(x[i], 8388608, 8388607);
        bytes[p] = r & 0xff;
        bytes[p + 1] = (r >> 8) & 0xff;
        bytes[p + 2] = (r >> 16) & 0xff;
      }
    }
    return buffer;
  }

  for (let c = 0; c < nch; c++) {
    const x = chs[c];
    const len = x.length;
    let p = o + c * 4;
    for (let i = 0; i < len; i++, p += blockAlign) {
      view.setInt32(p, quantise(x[i], 2147483648, 2147483647), true);
    }
  }
  return buffer;
}

// round-half-to-even of v·scale, clipped to [−scale, max]; NaN → 0.
function quantise(v, scale, max) {
  if (v !== v) return 0;
  const s = v * scale;
  if (s >= max) return max;
  if (s <= -scale) return -scale;
  let r = Math.round(s); // ties go up …
  if (r - s === 0.5 && (r & 1) !== 0) r -= 1; // … so pull odd results of a tie back to even
  return r;
}

function fourCC(view, offset) {
  return String.fromCharCode(
    view.getUint8(offset), view.getUint8(offset + 1), view.getUint8(offset + 2), view.getUint8(offset + 3),
  );
}

/**
 * Decode a WAV file.
 * Supports PCM 8 (unsigned) / 16 / 24 / 32-bit, IEEE float 32 / 64-bit, plain and
 * WAVE_FORMAT_EXTENSIBLE headers, any chunk order, odd-sized chunks (pad byte), and files
 * whose data chunk size is missing or larger than the file (streamed / truncated files: what is
 * there is decoded).
 * Throws an Error with a readable message for anything that is not a decodable WAV.
 *
 * @param {ArrayBuffer|ArrayBufferView} data the file bytes
 * @returns {{channels: Float32Array[], sampleRate: number, bitDepth: number, float: boolean}}
 */
export function decodeWav(data) {
  let view;
  if (data instanceof ArrayBuffer) view = new DataView(data);
  else if (ArrayBuffer.isView(data)) view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  else throw new TypeError('decodeWav: expected an ArrayBuffer or a typed array');

  const size = view.byteLength;
  if (size < 12) throw new Error('Not a WAV file (too short)');
  const riff = fourCC(view, 0);
  if ((riff !== 'RIFF' && riff !== 'RF64') || fourCC(view, 8) !== 'WAVE') {
    throw new Error('Not a WAV file (missing RIFF/WAVE header)');
  }

  let fmt = null;
  let dataOffset = -1;
  let dataSize = 0;
  let rf64DataSize = -1;
  let pos = 12;
  while (pos + 8 <= size) {
    const id = fourCC(view, pos);
    let chunkSize = view.getUint32(pos + 4, true);
    const body = pos + 8;
    if (id === 'fmt ') {
      if (chunkSize < 16 || body + 16 > size) throw new Error('Corrupt WAV file (bad fmt chunk)');
      fmt = {
        tag: view.getUint16(body, true),
        channels: view.getUint16(body + 2, true),
        sampleRate: view.getUint32(body + 4, true),
        blockAlign: view.getUint16(body + 12, true),
        bits: view.getUint16(body + 14, true),
      };
      if (fmt.tag === WAVE_FORMAT_EXTENSIBLE) {
        if (chunkSize < 40 || body + 40 > size) throw new Error('Corrupt WAV file (bad extensible fmt chunk)');
        // The first two bytes of the SubFormat GUID are the real format tag.
        fmt.tag = view.getUint16(body + 24, true);
      }
    } else if (id === 'ds64' && chunkSize >= 24 && body + 24 <= size) {
      // RF64: the real data size is a 64-bit field here.
      rf64DataSize = view.getUint32(body + 8, true) + view.getUint32(body + 12, true) * 4294967296;
    } else if (id === 'data') {
      dataOffset = body;
      if (chunkSize === 0xffffffff && rf64DataSize >= 0 && body + rf64DataSize <= size) {
        chunkSize = rf64DataSize;
      } else if (chunkSize === 0xffffffff || body + chunkSize > size) {
        // Length unknown (streamed) or running past the end (truncated): take what is there.
        chunkSize = size - body;
      } else if (chunkSize === 0 && body < size && !isChunkChain(view, body, size)) {
        // Some streaming writers leave the size at 0 and just append the samples.
        chunkSize = size - body;
      }
      dataSize = chunkSize;
      if (fmt) break; // everything needed is known; later chunks (LIST, id3 …) are ignored
    }
    pos = body + chunkSize + (chunkSize & 1); // chunks are word-aligned
  }

  if (!fmt) throw new Error('Corrupt WAV file (no fmt chunk)');
  if (dataOffset < 0) throw new Error('Corrupt WAV file (no data chunk)');
  const { tag, bits } = fmt;
  const nch = fmt.channels;
  if (nch < 1) throw new Error('Corrupt WAV file (zero channels)');
  if (!(fmt.sampleRate > 0)) throw new Error('Corrupt WAV file (sample rate 0)');
  const isFloat = tag === WAVE_FORMAT_IEEE_FLOAT;
  if (tag !== WAVE_FORMAT_PCM && !isFloat) {
    throw new Error(`Unsupported WAV encoding (format tag 0x${tag.toString(16)}); only PCM and float are supported`);
  }
  if (isFloat ? bits !== 32 && bits !== 64 : bits !== 8 && bits !== 16 && bits !== 24 && bits !== 32) {
    throw new Error(`Unsupported WAV sample format (${bits}-bit ${isFloat ? 'float' : 'PCM'})`);
  }

  const bytesPerSample = bits >> 3;
  const minAlign = nch * bytesPerSample;
  const blockAlign = fmt.blockAlign >= minAlign ? fmt.blockAlign : minAlign;
  const frames = Math.floor(dataSize / blockAlign);
  const channels = new Array(nch);
  for (let c = 0; c < nch; c++) {
    const out = new Float32Array(frames);
    let p = dataOffset + c * bytesPerSample;
    if (isFloat && bits === 32) {
      for (let i = 0; i < frames; i++, p += blockAlign) {
        const v = view.getFloat32(p, true);
        out[i] = v === v ? v : 0;
      }
    } else if (isFloat) {
      for (let i = 0; i < frames; i++, p += blockAlign) {
        const v = view.getFloat64(p, true);
        out[i] = v === v ? v : 0;
      }
    } else if (bits === 16) {
      for (let i = 0; i < frames; i++, p += blockAlign) out[i] = view.getInt16(p, true) / 32768;
    } else if (bits === 24) {
      for (let i = 0; i < frames; i++, p += blockAlign) {
        const v = view.getUint8(p) | (view.getUint8(p + 1) << 8) | (view.getInt8(p + 2) << 16);
        out[i] = v / 8388608;
      }
    } else if (bits === 32) {
      for (let i = 0; i < frames; i++, p += blockAlign) out[i] = view.getInt32(p, true) / 2147483648;
    } else {
      for (let i = 0; i < frames; i++, p += blockAlign) out[i] = (view.getUint8(p) - 128) / 128;
    }
    channels[c] = out;
  }
  return { channels, sampleRate: fmt.sampleRate, bitDepth: bits, float: isFloat };
}

// True when the bytes from `pos` to the end of the file parse as a clean sequence of RIFF chunks
// (printable ids, sizes that add up exactly). Used to tell an empty data chunk followed by
// metadata from a "size 0 = unknown" streamed file.
function isChunkChain(view, pos, size) {
  while (pos < size) {
    if (pos + 8 > size) return false;
    for (let i = 0; i < 4; i++) {
      const ch = view.getUint8(pos + i);
      if (ch < 0x20 || ch > 0x7e) return false;
    }
    const chunkSize = view.getUint32(pos + 4, true);
    pos += 8 + chunkSize;
    if (pos > size) return false;
    if (pos < size) pos += chunkSize & 1;
  }
  return true;
}
