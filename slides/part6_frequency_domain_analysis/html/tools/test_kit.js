'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const d = require('../part6_frequency_domain_analysis/js/dsp-kit.js');
const {A, B, C, D, E, F, G, H, I, J, K, L, M} = d.Records;
const source = fs.readFileSync(path.join(__dirname, '../../storyboard/_work/spectrum_values.txt'), 'utf8');
const rows = source.split(/\r?\n/);
const after = (prefix, n = 1) => {
  const index = rows.findIndex(s => s.startsWith(prefix));
  assert.ok(index >= 0, prefix);
  return rows.slice(index + 1, index + 1 + n);
};
const close = (actual, expected, tolerance = 0.001) => {
  assert.ok(Math.abs(actual - expected) <= tolerance, actual + ' vs ' + expected);
};

function bins(row, spectrum, scale = x => x, digits) {
  const step = spectrum.freqs[1] - spectrum.freqs[0];
  for (const token of row.trim().split(/\s+/)) {
    const [frequency, expected] = token.split(':').map(Number);
    const k = Math.round(frequency / step);
    close(spectrum.freqs[k], frequency);
    const value = scale(spectrum.values[k]);
    close(digits === undefined ? value : Number(value.toFixed(digits)), expected);
  }
}

test('A two coherent lines, mean square, and integrated density', () => {
  const [line] = after('A two tones');
  bins(line, d.amplitude(A.samples, A.fs));
  const sum = ({values}) => values.reduce((a, b) => a + b, 0);
  const meanSquare = A.samples.reduce((a, b) => a + b * b, 0) / A.samples.length;
  close(meanSquare, 2.5);
  close(sum(d.power(A.samples, A.fs)), meanSquare);
  close(sum(d.density(A.samples, A.fs)), meanSquare);
  close(sum(d.density(A.samples, A.fs, {pad: 256})) * A.fs / 256, meanSquare);
});

test('B hand transforms and endpoint scaling', () => {
  const expected = [
    [[0, 2, 0, 2], [0, 0, 0, 0]],
    [[4, 4, 0, 4], [0, 0, 0, 0]],
    [[0, 0, 0, 0], [0, -2, 0, 2]],
  ];
  B.samples.forEach((samples, i) => {
    const {re, im} = d.dft(samples);
    for (let j = 0; j < samples.length; j++) {
      close(re[j], expected[i][0][j]);
      close(im[j], expected[i][1][j]);
    }
  });
  close(d.amplitude([3, 1, 3, 1], 4).values[0], 2);
  close(d.amplitude([3, 1, 3, 1], 4).values[2], 1);
  close(d.amplitude(d.sample(d.tone(2), 5, 1), 5).values[2], 1);
  assert.throws(() => d.amplitude([], 64), /at least one sample/);
  assert.throws(() => d.amplitude([1, 2], 64, {pad: 1}), /final DFT length/);
  assert.throws(() => d.amplitude([1, 2], 64, {window: [1]}), /Window length/);
  assert.throws(() => d.amplitude([1, 2], 64, {window: [0, 0]}), /normalization/);
  assert.throws(() => d.dense([1], 0, [0]), /Sample rate/);
  assert.throws(() => d.weights('missing', 4), /Unknown window/);
});

test('C cost and D square-wave harmonic checks', () => {
  after('C cost', 3).forEach((row, i) => {
    const [n, direct, fft, ratio] = row.split(' ').map(Number);
    assert.equal(C.sizes[i], n);
    assert.equal(C.direct(n), direct);
    assert.equal(C.fft(n), fft);
    close(Number((direct / fft).toFixed(1)), ratio);
  });
  const amplitudes = JSON.parse(rows.find(line => line.startsWith('D square')).split('4/(pi k) ')[1]);
  D.harmonics.forEach((k, i) => close(D.amplitude(k), amplitudes[i]));
  after('D square', 4).forEach(row => {
    const [, top, peak] = row.match(/harmonic (\d+) peak ([\d.]+)/);
    const fn = D.fn(Number(top));
    let max = 0;
    for (let i = 1; i < 20000; i++) max = Math.max(max, fn(i / 40000));
    close(max, Number(peak));
  });
});

test('E leakage for both frequencies and all three windows', () => {
  for (const row of after('E leakage', 6)) {
    const [, frequency, window, data] = row.match(/^(\S+) (\S+) (.+)$/);
    bins(data, d.amplitude(E.samples(Number(frequency)), E.fs, {window}));
  }
  close(d.weights('hann', 100)[99], 0.5 - 0.5 * Math.cos(2 * Math.PI * 99 / 100));
});

test('F weak tone beside strong tone for all windows, at reference dB precision', () => {
  for (const row of after('F weak', 6)) {
    const [, window, signal, data] = row.match(/^(\S+) (strong only|both) (.+)$/);
    const samples = signal === 'both' ? F.samples : F.strong;
    bins(data, d.amplitude(samples, F.fs, {window}), a => 20 * Math.log10(a), 1);
  }
});

test('G window response sidelobes, widths and half-bin readings', () => {
  for (const row of after('G side', 3)) {
    const [, name, side, first, width, half] = row.match(/^(\S+) (\S+) (\S+) (\S+) half-bin reading (\S+)$/);
    const window = G.weights(name);
    const grid = Float64Array.from({length: G.pad / 2 + 1}, (_, i) => i * G.n / G.pad);
    const values = d.dense(window, G.n, grid);
    const dc = values[0];
    for (let i = 1; i < grid.length - 1; i++) values[i] /= 2 * dc;
    values[0] = 1;
    values[values.length - 1] /= dc;
    const nullIndex = values.findIndex((v, i) => i < values.length - 1 && values[i + 1] > v);
    const sideMax = values.subarray(nullIndex).reduce((a, b) => Math.max(a, b), 0);
    close(Number((20 * Math.log10(sideMax)).toFixed(1)), Number(side));
    close(Number(grid[nullIndex].toFixed(2)), Number(first));
    const threshold = values.findIndex(v => v < 2 ** -0.5);
    close(Number((2 * grid[threshold]).toFixed(2)), Number(width));
    close(values[128], Number(half));
  }
});

test('H local peak counts, frequencies and amplitudes for 8 record/window pairs', () => {
  const grid = Float64Array.from({length: 999}, (_, i) => (1601 + i) / 200);
  for (const row of after('H two tones', 8)) {
    const [, seconds, window, bin, expected] = row.match(/^(\S+) s (\S+) bin (\S+) peaks (.+)$/);
    close(1 / Number(seconds), Number(bin));
    const reference = JSON.parse(expected.replace(/\(/g, '[').replace(/\)/g, ']'));
    const a = d.dense(H.samples(Number(seconds)), H.fs, grid, window);
    const peaks = [];
    for (let i = 1; i < a.length - 1; i++) {
      if (a[i] > 0.5 && a[i] > a[i - 1] && a[i] > a[i + 1]) {
        peaks.push([grid[i], a[i]]);
      }
    }
    assert.equal(peaks.length, reference.length);
    peaks.forEach(([frequency, amplitude], i) => {
      // The reference is rounded to 0.01, including half-step ties at this frequency grid.
      close(frequency, reference[i][0], 0.005001);
      close(amplitude, reference[i][1], 0.005001);
    });
  }
});

test('I zero-padding gives more samples of the same spectrum', () => {
  const [row] = after('I zero-padding');
  const padded = d.amplitude(I.samples, I.fs, {pad: I.pad});
  bins(row, padded);
  const raw = d.amplitude(I.samples, I.fs);
  raw.values.forEach((v, i) => close(v, padded.values[i * 4]));
});

test('J exact NumPy noise gives the referenced tone and background at all lengths', () => {
  for (const row of after('J noise', 3)) {
    const [, t, line, median, peak] = row.match(/^(\d+) s tone (\S+) median other bins (\S+) largest other (\S+)$/);
    const index = 25 * Number(t);
    const values = Array.from(d.amplitude(J.samples(Number(t)), J.fs).values);
    close(values[index], Number(line));
    const other = values.slice(1, -1).filter((_, i) => i + 1 !== index).sort((a, b) => a - b);
    const m = other.length / 2;
    close((other[m - 1] + other[m]) / 2, Number(median));
    close(other[other.length - 1], Number(peak));
  }
  const j = J.samples(16);
  assert.deepEqual(j.slice(0, 200), J.samples(1));
  assert.ok(j.some((value, i) => value !== j[i + 8]));
  close(J.noiseDensity, 0.0025);
  assert.throws(() => J.samples(17), /limited to 16 seconds/);
});

test('K motor lines at 25/50/75 Hz sum to the reference mean square', () => {
  const [row] = after('K motor');
  const [data, meanSquare] = row.split(' power ');
  bins(data, d.amplitude(K.samples, K.fs));
  close(d.power(K.samples, K.fs).values.reduce((a, b) => a + b, 0), Number(meanSquare));
  close(K.rpm / 60, 25);
});

test('L reversal leaves magnitudes equal and M folds to 30 Hz', () => {
  const first = d.amplitude(L.samples, L.fs).values;
  const reverse = d.amplitude(L.reversed, L.fs).values;
  for (let i = 0; i < first.length; i++) close(first[i], reverse[i], 1e-12);
  close(first[10], 0.5);
  close(first[40], 0.5);
  const {values, freqs} = d.amplitude(M.samples, M.fs);
  const at = values.indexOf(Math.max(...values));
  close(freqs[at], 30);
  close(values[at], 1);
});

test('motion helpers finish correctly, including before their starts', () => {
  assert.equal(d.ease(-1), 0);
  assert.equal(d.ease(3), 1);
  assert.equal(d.ramp(0, 1, 1), 0);
  assert.equal(d.ramp(1, 1, 0), 1);
  assert.equal(d.loop(-1, 4), 3);
  assert.equal(d.spring(-1), 0);
  close(d.spring(20), 1);
  close(d.stagger(1.5, 2, 0.5, 1), 0.5);
});
