# Part 6 scene kit

Load `motion-kit.js`, `noise-data.js`, `dsp-kit.js` in that order. Load the runtime,
topic icons and registered scene scripts before `app.js`. All scripts work from disk.
`DspKit` is also a Node CommonJS module.

## Runtime

- `Scene.register(id, {controls?, setup?, step?, draw, change?, dispose?})` attaches a scene by slide ID.
- `draw(api, t, dt)` receives slide time and frame delta in seconds. Draw from time and step state.
- `api.stage`, `api.stepStarted`, `api.since` give the current step, its start on the slide clock,
  and its age. Step numbers start at 1, or 0 for a slide with zero steps.
- `api.slide`, `api.panel`, `api.reading()` identify the slide, its visual panel and reading mode.
- `api.surface` is measured and cleared by the runtime before drawing when the slide has `canvas[data-scene]`.
- `controls` takes `{type:'choice', label, options, value}` or `{type:'range', label, min, max, step, value, unit}`.
  Choice options are strings. Read current values in `api.values[label]`. Range values are numbers.
- `api.setValue(label, value)` updates the display and value of a registered control silently from a step.
  A user edit also invokes `change(api)`.
- `DeckRuntime.seek(step, seconds = 0)` pauses and draws the requested step at that age, with slide time
  equal to the supplied age. Reading mode and Shift+Right finish the transition at age 20 and keep the clock running.

## Calculation

- `tone(f, a = 1, phase = 0)` returns a cosine function of seconds, with phase in radians.
- `mix(...signals)` adds functions of seconds.
- `sample(fn, fs, seconds)` takes round(fs × seconds) samples starting at time zero.
- `dft(samples)` returns all unnormalized complex bins as parallel `{re, im}` Float64Arrays.
- `weights(name, n)` returns `n` weights for `rect` (also `rectangular`), `hann` or `hamming`. The tapers are periodic.
- `amplitude(samples, fs, {window = 'rect', pad = samples.length} = {})` returns one-sided
  `{freqs, values}`, normalized by the sum of weights. `window` can also be an array. `pad` is the final DFT length.
- `power(samples, fs, options)` returns one-sided line power in the same shape, using squared coherent gain.
  With a rectangular window and no padding, summing the bins gives the record's mean square.
- `density(samples, fs, options)` returns one-sided power per Hz in the same shape, normalized by fs × sum(w²).
- `dense(samples, fs, freqs, window = 'rect')` gives amplitudes in requested-frequency order.
  For calculations called by draw, cache spectra in setup or change and reuse them across frames.

| Record | Fields |
|---|---|
| A | fs, seconds, fn, parts (3 and 8 Hz functions), samples |
| B | samples (three four-point records) |
| C | sizes, direct(n), fft(n) operation-count examples |
| D | harmonics, tops, amplitude(k), fn(top) for the odd sine sum |
| E | fs, seconds, frequencies, windows, samples(f) |
| F | fs, seconds, windows, strong, weak, samples (both) |
| G | n, pad, windows, weights(name) for window response |
| H | fs, durations, windows, pad, samples(seconds) |
| I | fs, seconds, pad, samples |
| J | fs, durations, noiseDensity, samples(seconds), NumPy seed 42 noise |
| K | fs, seconds, rpm, fn, samples |
| L | fs, seconds, samples, reversed |
| M | fs, seconds, frequency, fn, samples |
| N | fundamental (220), sizes {flute, violin} of harmonics 1–4, fn(name) function of seconds; example values, not measured |

## Drawing

Pass the surface `s` and a box `{x, y, w, h}` in CSS pixels. Use `s.label` as the type size.
Flat style colours are `line` (outlines), `mid` (active), `deep` (dark parts), `pale`, `card` (white), `sky` (stage), `edge`
(card border, soft shadow) and `soft` (pale orange). Signal colours are `ink`, `blue`, `orange`, `purple`, `teal`, `grey`, `grid`, `paper` and `steel`
from CSS. Use labels and dash patterns to distinguish traces. `DASH` and `DOT_DASH` are supplied.

- `axes(s, box, {x:[lo, hi, ticks, title], y:[...]})` draws a grid and returns chart maps X and Y.
  Ticks are explicit arrays or the number of equal intervals. Reuse the config object for static axes.
  Pass a new config object when any axis settings change.
- `trace(s, chart, fnOrSamples, time, {fs, window, color, dash, tip, width, alpha, resolution} = {})`
  draws until time, with an optional rolling window in seconds. Supply fs with samples. For functions,
  resolution is points per horizontal CSS pixel, capped at 960 points total.
- `stems(s, chart, [{x,y,color?,dash?,tag?,growth?}], {growth, base, color, dash, tags} = {})`
  draws from base (zero if in range). Growth is 0–1 or a function (index, point).
- `curve(s, chart, [{x,y}], {color, dash, width} = {})` connects explicit points.
- `shaft(s, box, angle, {color = 'deep'} = {})` draws a flat shaft end with bolts and an orange key that turns.
- `card(s, box, {fill = 'card', line = 'edge', radius = 0.35} = {})` draws a rounded white card; radius is in label heights.
- `plate(s, text, x, y, {color = 'ink', fill = 'card', alpha = 1} = {})` centres a word on a small white plate, kept inside the canvas.
- `phasor(s, box, angle, {magnitude = 1, color = 'blue'} = {})` draws an arrow and its horizontal projection.
- `bracket(s, box, x1, x2, y, text = '')` marks a horizontal span.
- `label(s, box, text, x, y, {color, align} = {})` keeps chart text inside the box.
- `rings(s, box, t, {x, y, speed, period, count, color} = {})` draws expanding wave fronts.
- `sampleDots(s, chart, samples, fs, {until, color, hollow} = {})` marks sample times through until.
- `weightsCurve(s, chart, values, {fs, color, dash, width} = {})` shows weights along the time axis.
- `tally(s, box, products, since, {gap, duration, digits} = {})` animates signed terms and returns the sum landed.
- `bearing(s, box, sampleIndex, state = 'healthy')` draws the MotionKit bearing. States are healthy, notch, rough.

## Motion

- `ease(p)` clamps a smoothstep between zero and one.
- `ramp(since, start = 0, duration = 1)` eases from zero to one after start.
- `loop(t, period)` gives elapsed seconds within a positive period.
- `spring(since, frequency = 2, damping = 5)` gives a damped approach to one, with frequency in Hz.
- `stagger(since, i, gap, duration)` starts the ramp for item i at i × gap.
- `flyNumber(s, value, {x,y}, {x,y}, progress, box = fullSurface)` moves the exact value between points.

## Complete example

```js
(() => {
  'use strict';

  const d = DspKit;
  const [base, extra] = d.Records.A.parts;
  const switchName = 'Add 8 Hz';
  const lines = [{x: 3, y: 2, tag: '3 Hz'}, {x: 8, y: 1, tag: '8 Hz', color: 'orange', dash: d.DASH}];
  const timeAxes = {x: [0, 1, [0, 0.5, 1], 'Time (s)'], y: [-3, 3, [-3, 0, 3], 'Reading (units)']};
  const rateAxes = {x: [0, 10, [0, 3, 8, 10], 'Frequency (Hz)'], y: [0, 2, [0, 1, 2], 'Size (units)']};

  Scene.register('add-eight-hz', {
    controls: [{type: 'choice', label: switchName, options: ['Off', 'On'], value: 'Off'}],
    step(stage, api) {
      api.setValue(switchName, stage === 2 ? 'On' : 'Off');
      api.switchedAt = 0;
      api.manualSwitch = false;
    },
    change(api) {
      api.switchedAt = api.since;
      api.manualSwitch = true;
    },
    draw(api, t) {
      const s = api.surface;
      if (!s) return;
      const margin = s.label * 0.22;
      const width = (s.w - 3 * margin) / 2;
      const footer = s.label * 1.5;
      const box = {x: margin, y: margin, w: width, h: s.h - footer - margin};
      const time = d.axes(s, box, timeAxes);
      const rate = d.axes(s, {...box, x: 2 * margin + width}, rateAxes);
      const cursor = d.loop(t, 4) / 4;
      const on = api.values[switchName] === 'On';
      const p = d.ramp(api.since, api.switchedAt, 0.6);
      const gain = on ? p : api.stage >= 3 || api.manualSwitch ? 1 - p : 0;
      const resolution = 0.5;
      d.trace(s, time, base, cursor, {tip: gain === 0, resolution});
      if (gain > 0) {
        d.trace(s, time, extra, cursor, {color: 'orange', dash: d.DASH, alpha: gain, tip: false, resolution});
        d.trace(s, time, t => base(t) + gain * extra(t), cursor, {color: 'ink', resolution});
      }
      const blue = api.stage === 1 ? d.ramp(api.since, 0, 4) : 1;
      d.stems(s, rate, lines, {growth: i => i === 0 ? blue : gain});
      const foot = {x: margin, y: s.h - footer, w: width, h: footer};
      d.shaft(s, {...foot, w: footer}, 6 * Math.PI * t / 4);
      d.label(s, foot, 'Slowed playback', foot.x + footer, foot.y + footer / 2, {align: 'left'});
    },
  });
})();
```
