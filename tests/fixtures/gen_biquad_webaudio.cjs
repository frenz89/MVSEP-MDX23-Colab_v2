#!/usr/bin/env node
// Generate tests/fixtures/biquad_webaudio.json — what a real browser's BiquadFilterNode does.
//
// Run:  node tests/fixtures/gen_biquad_webaudio.cjs
// Needs the `playwright` package with its Chromium build (global install is fine: NODE_PATH).
// Nothing is downloaded and the tests never start a browser — they only read the JSON.
//
// For every case the page asks the native node for
//   * getFrequencyResponse() magnitudes at a few frequencies, and
//   * its impulse response, by rendering a unit impulse through the node in an OfflineAudioContext.
// tests/js/biquad.test.mjs checks biquadCoeffs / magnitudeDb / Biquad against both.

const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const OUT = path.join(__dirname, 'biquad_webaudio.json');
const TYPES = ['lowpass', 'highpass', 'bandpass', 'notch', 'allpass', 'peaking', 'lowshelf', 'highshelf'];
const FREQS = [20, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000];
const IMPULSE_LENGTH = 48;

// q is in dB for lowpass/highpass and linear for the other types (the same number is used for both).
const PARAMS = [
  { sampleRate: 44100, freq: 120, q: 0.7071, gainDb: 6 },
  { sampleRate: 44100, freq: 1000, q: 1, gainDb: -9 },
  { sampleRate: 44100, freq: 6500, q: 4.5, gainDb: 12 },
  { sampleRate: 48000, freq: 3000, q: -3.0103, gainDb: -4.5 }, // Butterworth for lowpass/highpass
  { sampleRate: 48000, freq: 80, q: 12, gainDb: 3 },
];
// Degenerate settings: the browser's limits are what the app must reproduce.
const EDGE_PARAMS = [
  { sampleRate: 44100, freq: 0, q: 1, gainDb: 6, label: 'freq 0' },
  { sampleRate: 44100, freq: 22050, q: 1, gainDb: 6, label: 'freq Nyquist' },
  { sampleRate: 44100, freq: 1000, q: 0, gainDb: 6, label: 'q 0' },
];

async function main() {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const version = browser.version();
  const cases = [];
  for (const edge of [false, true]) {
    for (const p of edge ? EDGE_PARAMS : PARAMS) {
      for (const type of TYPES) {
        const result = await page.evaluate(async ({ type, p, FREQS, IMPULSE_LENGTH }) => {
          const ctx = new OfflineAudioContext(1, IMPULSE_LENGTH, p.sampleRate);
          const buffer = ctx.createBuffer(1, IMPULSE_LENGTH, p.sampleRate);
          buffer.getChannelData(0)[0] = 1;
          const src = ctx.createBufferSource();
          src.buffer = buffer;
          const filter = ctx.createBiquadFilter();
          filter.type = type;
          filter.frequency.value = p.freq;
          filter.Q.value = p.q;
          filter.gain.value = p.gainDb;
          src.connect(filter).connect(ctx.destination);
          src.start();
          const mag = new Float32Array(FREQS.length);
          const phase = new Float32Array(FREQS.length);
          filter.getFrequencyResponse(new Float32Array(FREQS), mag, phase);
          const rendered = await ctx.startRendering();
          return { magnitude: Array.from(mag), impulse: Array.from(rendered.getChannelData(0)) };
        }, { type, p, FREQS, IMPULSE_LENGTH });
        cases.push({ type, sampleRate: p.sampleRate, freq: p.freq, q: p.q, gainDb: p.gainDb, edge, label: p.label || null, ...result });
      }
    }
  }
  await browser.close();
  const doc = {
    generator: 'tests/fixtures/gen_biquad_webaudio.cjs',
    reference: `Chromium ${version} BiquadFilterNode (getFrequencyResponse + OfflineAudioContext impulse response)`,
    freqs: FREQS,
    cases,
  };
  fs.writeFileSync(OUT, JSON.stringify(doc) + '\n');
  console.log(`wrote ${OUT}: ${cases.length} cases from Chromium ${version}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
