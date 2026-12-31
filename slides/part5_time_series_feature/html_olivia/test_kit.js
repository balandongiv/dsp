'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const deck = path.join(__dirname, 'part5_time_series_feature', 'js');
const {
  features, bearingAngles, glitchStart, glitchLength, glitchSpan, glitchSample, stemPositions,
} = require(path.join(deck, 'motion-kit.js'));

const context = {window: {}};
vm.runInNewContext(fs.readFileSync(path.join(deck, 'signals.js'), 'utf8'), context);
const signals = context.window.Signals;

test('features: motor RMS, raw population kurtosis and crest factor', () => {
  const cases = [
    ['healthy', '1.81', '2.97', '3.5'],
    ['early', '2.28', '8.3', '7.2'],
    ['glitch', '1.83', '6.3', '13.7'],
  ];
  for (const [key, rms, kurtosis, crest] of cases) {
    const samples = signals[key];
    assert.equal(samples.length, 10000);
    const result = features(samples);
    assert.equal(result.rms.toFixed(2), rms);
    assert.equal(result.kurtosis.toFixed(kurtosis.split('.')[1].length), kurtosis);
    assert.equal(result.crestFactor.toFixed(1), crest);
  }
});

test('features: equal RMS for A, B and C and distinct raw kurtosis', () => {
  for (const [key, expected] of [['A', '1.50'], ['B', '4.00'], ['C', '2.50']]) {
    const result = features(signals[key]);
    assert.equal(result.rms.toFixed(2), '2.00');
    assert.equal(result.kurtosis.toFixed(2), expected);
  }
  const result = features(signals.B);
  assert.deepEqual(result, {
    mean: 0, rms: 2, sd: 2, skewness: 0, kurtosis: 4, crestFactor: 2, peak: 4, mav: 1,
  });
  assert.equal(features([0, 1, 2, 5]).mean, 2);
  assert.ok(features([0, 1, 2, 5]).skewness > 0);
});

test('features: empty and constant records cannot report shape at zero SD', () => {
  const empty = features([]);
  assert.ok(Number.isNaN(empty.mean));
  assert.ok(Number.isNaN(empty.kurtosis));
  const constant = features([3, 3, 3]);
  assert.equal(constant.sd, 0);
  assert.ok(Number.isNaN(constant.kurtosis));
  assert.ok(Number.isNaN(constant.skewness));
  assert.ok(Number.isNaN(features([0, 0]).crestFactor));
});

test('bearing: contact at the recorded impact samples, and rolling ratios between impacts', () => {
  for (const sample of [50, 250, 450, 9850]) {
    const {cage} = bearingAngles(sample);
    const offset = (cage - Math.PI / 2) / (Math.PI / 4);
    const errorDegrees = 45 * Math.abs(offset - Math.round(offset));
    assert.ok(errorDegrees <= 0.5, 'sample ' + sample + ': ' + errorDegrees + '°');
  }
  const start = bearingAngles(50);
  const between = bearingAngles(150);
  const deltaCage = between.cage - start.cage;
  assert.ok(Math.abs(deltaCage / (between.shaft - start.shaft) - 0.42) < 1e-12);
  assert.ok(Math.abs((between.spin - start.spin) * 0.16 + deltaCage) < 1e-12);
  assert.ok(Math.abs(deltaCage - Math.PI / 8) < 1e-12);
});

test('A2 glitch loop: 0.1 s window, one glitch and eight correctly phased bearing impacts', () => {
  assert.equal(glitchStart, 4200);
  assert.equal(glitchLength, 1600);
  assert.equal(glitchSpan, 1000);
  assert.equal(glitchSample(4199), 5799);
  assert.equal(glitchSample(5800), 4200);
  assert.equal(glitchSample(7400), 4200);
  const changed = [];
  const impacts = [];
  for (let i = glitchStart; i < glitchStart + 3 * glitchLength; i++) {
    const j = glitchSample(i);
    if (signals.glitch[j] !== signals.healthy[j]) changed.push(i);
    if ((j - 50) % 200 === 0) {
      impacts.push(i);
      const baseline = signals.healthy;
      const fault = signals.early;
      assert.equal(fault[j], baseline[j], 'the ring-down starts with a zero crossing at contact');
      assert.ok(fault[j + 1] > baseline[j + 1], 'the first excursion immediately follows contact');
      assert.ok(fault[j + 3] < baseline[j + 3], 'the excursion reverses during ring-down');
      const slots = (bearingAngles(i).cage - Math.PI / 2) / (Math.PI / 4);
      assert.ok(Math.abs(slots - Math.round(slots)) < 1e-10);
    }
  }
  assert.deepEqual(changed, [5000, 6600, 8200]);
  assert.equal(impacts.length, 24);
  assert.ok(impacts.slice(1).every((sample, i) => sample - impacts[i] === 200));
  const progress = (a, b) => bearingAngles(b).shaft - bearingAngles(a).shaft;
  assert.ok(Math.abs(progress(5799, 5800) - progress(5798, 5799)) < 1e-10);
  const fullRecordGlitches = [];
  for (const [i, value] of signals.glitch.entries()) {
    if (value !== signals.healthy[i]) fullRecordGlitches.push(i);
  }
  assert.deepEqual(fullRecordGlitches, [5000]);
});

test('A2 periodic eight-sample window holds B through fractional positions and wraparound', () => {
  for (const end of [-1.51, -0.5, -0.01, 0, 6.49, 6.5, 6.75, 7.99, 16, 23.17]) {
    const window = [];
    const positions = [];
    stemPositions(end, 8, 0, 800, (i, x) => {
      window.push(signals.B[i]);
      positions.push(x);
    });
    assert.equal(window.length, 8);
    assert.equal(features(window).kurtosis, 4);
    assert.ok(positions.every(x => x >= 0 && x < 800));
    assert.ok(positions.slice(1).every((x, i) => Math.abs(x - positions[i] - 100) < 1e-10));
  }
});

test('b01 scope maps the glitch and zero to the same asymmetric scale', () => {
  const rows = [];
  const ctx = {
    beginPath() {},
    moveTo(x, y) { rows.push(y); },
    lineTo(x, y) { rows.push(y); },
    stroke() {},
  };
  const {envelope} = require(path.join(deck, 'motion-kit.js'));
  envelope({ctx}, [0, signals.glitch[5000]], {x: 0, y: 0, w: 10, h: 380}, 0, 2, {min: -11, max: 27});
  assert.deepEqual(rows, [270, 270, 20, 20]);
});

test('b01 directional shape: clipping B changes the sign while C retains its third moment', () => {
  const original = features(signals.B);
  const clipped = features(signals.B.map(x => Math.max(x, -2)));
  assert.equal(original.skewness, 0);
  assert.equal(clipped.skewness.toFixed(2), '1.35');
  assert.equal(features(signals.C).skewness, 0.75);
});

test('b01 duration: both windows contain the same glitch and report different kurtosis', () => {
  const full = signals.glitch;
  const central = full.slice(4500, 5500);
  assert.equal(central[500], full[5000]);
  assert.equal(central.length, 1000);
  for (const [data, rms, kurtosis, crest] of [[full, '1.83', '6.3', '13.7'], [central, '1.98', '27.2', '12.6']]) {
    const result = features(data);
    assert.equal(result.rms.toFixed(2), rms);
    assert.equal(result.kurtosis.toFixed(1), kurtosis);
    assert.equal(result.crestFactor.toFixed(1), crest);
  }
});

test('b04s: supplied D, its seventh-sample replacement and its offset retain their worked values', () => {
  const {D, Dspike, Doffset} = signals;
  const median = values => {
    const points = Array.from(values).sort((a, b) => a - b);
    return (points[3] + points[4]) / 2;
  };
  assert.equal(D.length, 8);
  assert.deepEqual(Array.from(Dspike, (sample, i) => sample - D[i]), [0, 0, 0, 0, 0, 0, 18, 0]);
  assert.equal(features(D).mean, 0);
  assert.equal(features(Dspike).mean, 2.25);
  assert.equal(median(D), 0);
  assert.equal(median(Dspike), 0);
  assert.equal(D.reduce((sum, value) => sum + value ** 2, 0), 20);
  assert.equal(features(D).sd.toFixed(2), '1.58');
  assert.equal(features(Doffset).sd, features(D).sd);
  assert.equal(Math.max(...D) - Math.min(...D), 4);
  assert.equal(Math.max(...Doffset) - Math.min(...Doffset), 4);
  assert.equal(features(D).peak, 2);
  assert.equal(features(Doffset).peak, 6);
  assert.equal(features(signals.B).rms.toFixed(2), '2.00');
});

test('b04s: the input gate admits all eight samples before complete-window readings', () => {
  const {windowPoints} = require(path.join(deck, 'motion-kit.js')).b04s;
  const visible = beat => windowPoints(beat, 100, 800, 8).filter(point => point.visible).length;
  assert.equal(visible(0), 0);
  assert.equal(visible(1), 1);
  assert.equal(visible(7), 7);
  assert.equal(visible(8), 8);
});
