((root) => {
  'use strict';

  const commonJS = typeof module === 'object' && module.exports;
  const motion = commonJS ? require('./motion-kit.js') : root.MotionKit;
  const TAU = 2 * Math.PI;
  const EMPTY = Object.freeze([]);
  const DASH = [9, 6];
  const DOT_DASH = [2, 5];
  const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
  const loop = (t, period) => ((t % period) + period) % period;
  const ease = p => {
    const x = clamp(p, 0, 1);
    return x * x * (3 - 2 * x);
  };
  const ramp = (since, start = 0, duration = 1) => duration > 0
    ? ease((since - start) / duration) : Number(since >= start);
  const spring = (since, frequency = 2, damping = 5) => since <= 0
    ? 0 : 1 - Math.exp(-damping * since) * Math.cos(TAU * frequency * since);
  const stagger = (since, i, gap, duration) => ramp(since, i * gap, duration);

  const tone = (f, a = 1, phase = 0) => t => a * Math.cos(TAU * f * t + phase);
  const mix = (...signals) => t => signals.reduce((sum, fn) => sum + fn(t), 0);
  const sample = (fn, fs, seconds) => Float64Array.from({length: Math.round(fs * seconds)}, (_, i) => fn(i / fs));

  function weights(name, n) {
    let offset = 1;
    let scale = 0;
    switch (name) {
      case 'rect':
      case 'rectangular':
      case undefined:
        break;
      case 'hann':
        offset = scale = 0.5;
        break;
      case 'hamming':
        offset = 0.54;
        scale = 0.46;
        break;
      default:
        throw new RangeError('Unknown window: ' + name);
    }
    return Float64Array.from({length: n}, (_, i) => offset - scale * Math.cos(TAU * i / n));
  }

  function atFrequency(samples, radians, re, im, k) {
    let real = 0;
    let imag = 0;
    for (let i = 0; i < samples.length; i++) {
      real += samples[i] * Math.cos(radians * i);
      imag -= samples[i] * Math.sin(radians * i);
    }
    re[k] = real;
    im[k] = imag;
  }

  function transform(samples, n, count) {
    const re = new Float64Array(count);
    const im = new Float64Array(count);
    for (let k = 0; k < count; k++) atFrequency(samples, TAU * k / n, re, im, k);
    return {re, im};
  }

  const dft = samples => transform(samples, samples.length, samples.length);

  function prepare(samples, window) {
    if (!samples.length) throw new RangeError('A spectrum needs at least one sample');
    const w = typeof window === 'string' || window === undefined ? weights(window, samples.length) : window;
    if (w.length !== samples.length) throw new RangeError('Window length must match the record');
    let sum = 0;
    let squares = 0;
    const data = Float64Array.from(samples, (x, i) => {
      sum += w[i];
      squares += w[i] * w[i];
      return x * w[i];
    });
    return {data, sum, squares};
  }

  function spectrum(samples, fs, {window, pad = samples.length} = {}, kind) {
    if (!Number.isFinite(fs) || fs <= 0) throw new RangeError('Sample rate must be positive');
    if (!Number.isInteger(pad) || pad < samples.length) throw new RangeError('Pad must be the final DFT length');
    const {data, sum, squares} = prepare(samples, window);
    const divisor = kind === 'amplitude' ? Math.abs(sum) : kind === 'power' ? sum * sum : fs * squares;
    if (!divisor) throw new RangeError('Window normalization is zero');
    const count = Math.floor(pad / 2) + 1;
    const {re, im} = transform(data, pad, count);
    const freqs = new Float64Array(count);
    const values = new Float64Array(count);
    for (let k = 0; k < count; k++) {
      const factor = k === 0 || 2 * k === pad ? 1 : 2;
      const squared = re[k] * re[k] + im[k] * im[k];
      freqs[k] = k * fs / pad;
      values[k] = factor * (kind === 'amplitude' ? Math.sqrt(squared) : squared) / divisor;
    }
    return {freqs, values};
  }

  const amplitude = (samples, fs, options) => spectrum(samples, fs, options, 'amplitude');
  const power = (samples, fs, options) => spectrum(samples, fs, options, 'power');
  const density = (samples, fs, options) => spectrum(samples, fs, options, 'density');

  function dense(samples, fs, freqs, window) {
    if (!Number.isFinite(fs) || fs <= 0) throw new RangeError('Sample rate must be positive');
    const {data, sum} = prepare(samples, window);
    if (!sum) throw new RangeError('Window normalization is zero');
    const re = new Float64Array(1);
    const im = new Float64Array(1);
    return Float64Array.from(freqs, f => {
      atFrequency(data, TAU * f / fs, re, im, 0);
      return Math.hypot(re[0], im[0]) / Math.abs(sum) * (f === 0 || f === fs / 2 ? 1 : 2);
    });
  }

  const sine = (f, a = 1) => tone(f, a, -Math.PI / 2);
  const main = tone(3, 2);
  const added = tone(8);
  const both = mix(main, added);
  const strong = sine(10.5);
  const weak = sine(16, 0.02);
  const durations = [0.5, 1, 2, 4];
  const windowNames = ['rect', 'hann', 'hamming'];
  const ordered = new Float64Array(400);
  ordered.set(sample(tone(5), 200, 1));
  ordered.set(sample(tone(20), 200, 1), 200);
  const motor = mix(tone(25), tone(50, 0.5), tone(75, 0.2));
  const alias = tone(70);
  const noiseTone = tone(25, 0.2);
  const Records = Object.freeze({
    A: {fs: 64, seconds: 1, fn: both, parts: [main, added], samples: sample(both, 64, 1)},
    B: {samples: [[1, 0, -1, 0], [3, 1, -1, 1], [0, 1, 0, -1]]},
    C: {sizes: [8, 1024, 2 ** 20], direct: n => n ** 2, fft: n => n * Math.log2(n)},
    D: {
      harmonics: [1, 3, 5, 7], tops: [1, 3, 9, 49], amplitude: k => 4 / (Math.PI * k),
      fn(top) {
        return mix(...Array.from({length: Math.ceil(top / 2)}, (_, i) => {
          const k = 2 * i + 1;
          return sine(k, 4 / (Math.PI * k));
        }));
      },
    },
    E: {fs: 100, seconds: 1, frequencies: [10, 10.5], windows: windowNames, samples: f => sample(sine(f), 100, 1)},
    F: {
      fs: 100, seconds: 1, windows: windowNames, strong: sample(strong, 100, 1),
      weak: sample(weak, 100, 1), samples: sample(mix(strong, weak), 100, 1),
    },
    G: {n: 256, pad: 65536, windows: windowNames, weights: name => weights(name, 256)},
    H: {
      fs: 100, durations, windows: ['rect', 'hann'], pad: 20000,
      samples: seconds => sample(mix(sine(10), sine(11)), 100, seconds),
    },
    I: {fs: 100, seconds: 1, pad: 400, samples: sample(strong, 100, 1)},
    J: {
      fs: 200, durations: [1, 4, 16], noiseDensity: 0.0025,
      samples(seconds) {
        const noise = commonJS ? require('./noise-data.js') : root.DspNoise;
        if (!noise) throw new Error('Load noise-data.js before using Record J');
        const size = Math.round(200 * seconds);
        if (size > noise.length) throw new RangeError('Record J noise is limited to 16 seconds');
        return sample(t => noiseTone(t) + noise[Math.round(200 * t)], 200, seconds);
      },
    },
    K: {fs: 1000, seconds: 2, rpm: 1500, fn: motor, samples: sample(motor, 1000, 2)},
    L: {fs: 200, seconds: 2, samples: ordered, reversed: ordered.slice().reverse()},
    M: {fs: 100, seconds: 1, frequency: 70, fn: alias, samples: sample(alias, 100, 1)},
    N: {
      fundamental: 220,
      sizes: {flute: [1, 0.3, 0.1, 0.05], violin: [1, 0.8, 0.6, 0.5]},
      fn: name => mix(...Records.N.sizes[name].map((size, i) => tone(220 * (i + 1), size, -Math.PI / 2))),
    },
  });

  function coated(s, box, draw) {
    if (box.w <= 0 || box.h <= 0) return;
    const {ctx} = s;
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();
    try {
      draw(ctx);
    } finally {
      ctx.restore();
    }
  }

  function label(s, box, text, x, y, {color = 'ink', align = 'center'} = {}) {
    coated(s, box, ctx => {
      const width = ctx.measureText(text).width;
      const left = align === 'left' ? x : align === 'right' ? x - width : x - width / 2;
      ctx.textAlign = 'left';
      ctx.fillStyle = s[color] || color;
      ctx.fillText(text, clamp(left, box.x + 2, box.x + box.w - width - 2),
        clamp(y, box.y + s.label / 2, box.y + box.h - s.label / 2));
    });
  }

  function tickValues(lo, hi, ticks) {
    if (Array.isArray(ticks) || ArrayBuffer.isView(ticks)) return ticks;
    const count = Math.max(1, ticks ?? 4);
    return Array.from({length: count + 1}, (_, i) => lo + (hi - lo) * i / count);
  }

  const tickText = v => String(+v.toPrecision(5)).replace('-', '−');

  const axesCache = new WeakMap();

  function axes(s, box, config) {
    if (typeof OffscreenCanvas !== 'function' || !s.px || box.w <= 0 || box.h <= 0) {
      return drawAxes(s, box, config);
    }
    if (!axesCache.has(s)) axesCache.set(s, new WeakMap());
    const layouts = axesCache.get(s);
    let entry = layouts.get(config);
    const {x, y, w, h} = box;
    if (!entry || entry.x !== x || entry.y !== y || entry.w !== w || entry.h !== h ||
        entry.px !== s.px || entry.label !== s.label || entry.font !== s.font ||
        entry.ink !== s.ink || entry.grid !== s.grid) {
      const buffer = new OffscreenCanvas(Math.ceil(w * s.px), Math.ceil(h * s.px));
      const ctx = buffer.getContext('2d');
      const sx = buffer.width / w;
      const sy = buffer.height / h;
      ctx.setTransform(sx, 0, 0, sy, -x * sx, -y * sy);
      ctx.font = s.ctx.font;
      ctx.textBaseline = 'middle';
      const chart = drawAxes({...s, ctx}, box, config);
      entry = {x, y, w, h, px: s.px, font: s.font, label: s.label, ink: s.ink, grid: s.grid, buffer, chart};
      layouts.set(config, entry);
    }
    s.ctx.drawImage(entry.buffer, x, y, w, h);
    return entry.chart;
  }

  function drawAxes(s, box, {x, y}) {
    const {ctx, label: size} = s;
    const [x0, x1, xt, xName] = x;
    const [y0, y1, yt, yName] = y;
    const xTicks = tickValues(x0, x1, xt);
    const yTicks = tickValues(y0, y1, yt);
    let leftWidth = 0;
    for (const tick of yTicks) leftWidth = Math.max(leftWidth, ctx.measureText(tickText(tick)).width);
    const left = box.x + Math.max(leftWidth + size * 0.62, size * 0.6);
    const right = Math.max(left + 1, box.x + box.w - Math.max(size * 0.65, ctx.measureText(tickText(xTicks[xTicks.length - 1])).width / 2 + size * 0.15));
    const top = box.y + size * (yName ? 1.35 : 0.63);
    const bottom = Math.max(top + 1, box.y + box.h - size * (xName ? 2.3 : 1.25));
    const plot = {x: left, y: top, w: right - left, h: bottom - top};
    const X = value => left + plot.w * (value - x0) / (x1 - x0);
    const Y = value => bottom - plot.h * (value - y0) / (y1 - y0);
    coated(s, box, () => {
      ctx.strokeStyle = s.grid;
      ctx.lineWidth = Math.max(1, size / 30);
      ctx.textAlign = 'center';
      ctx.fillStyle = s.ink;
      ctx.beginPath();
      let priorRight = -Infinity;
      for (const tick of xTicks) {
        const position = X(tick);
        const text = tickText(tick);
        const halfWidth = ctx.measureText(text).width / 2;
        ctx.moveTo(position, top);
        ctx.lineTo(position, bottom);
        if (position - halfWidth >= priorRight + size * 0.16) {
          ctx.fillText(text, position, bottom + size * 0.68);
          priorRight = position + halfWidth;
        }
      }
      ctx.textAlign = 'right';
      let previous = Infinity;
      for (const tick of yTicks) {
        const position = Y(tick);
        ctx.moveTo(left, position);
        ctx.lineTo(right, position);
        if (Math.abs(position - previous) >= size) {
          ctx.fillText(tickText(tick), left - size * 0.46, position);
          previous = position;
        }
      }
      ctx.stroke();
      ctx.strokeStyle = s.ink;
      motion.line(ctx, left, bottom, right, bottom);
      motion.line(ctx, left, top, left, bottom);
      ctx.textAlign = 'center';
      if (xName) ctx.fillText(xName, (left + right) / 2, bottom + size * 1.76);
      if (yName) label(s, box, yName, left, box.y + size * 0.5, {align: 'left'});
    });
    return {X, Y, box, plot, x0, x1, y0, y1};
  }

  function stroke(s, ctx, color, dash, width) {
    ctx.strokeStyle = ctx.fillStyle = s[color] || color;
    ctx.lineWidth = width ?? Math.max(1.5, s.label * 0.1);
    ctx.setLineDash(dash || EMPTY);
  }

  function trace(s, chart, signal, time, options = {}) {
    const {X, Y, plot, x0, x1} = chart;
    const {fs = 1, window, color = 'blue', dash, tip = true, width, alpha = 1, resolution = 1} = options;
    const isFn = typeof signal === 'function';
    const end = isFn ? time : Math.min(time, (signal.length - 1) / fs);
    const offset = window ? Math.max(0, end - window - x0) : 0;
    const hi = Math.min(end, x1 + offset);
    const lo = x0 + offset;
    if (hi < lo) return;
    coated(s, plot, ctx => {
      stroke(s, ctx, color, dash, width);
      ctx.globalAlpha *= alpha;
      ctx.beginPath();
      let tx;
      let ty;
      if (isFn) {
        const pixels = plot.w * (hi - lo) / (x1 - x0);
        const count = clamp(Math.ceil(pixels * resolution), 1, 960);
        for (let i = 0; i <= count; i++) {
          const t = lo + (hi - lo) * i / count;
          tx = X(t - offset);
          ty = Y(signal(t));
          if (i === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        }
      } else {
        const first = Math.max(0, Math.ceil(lo * fs));
        const last = Math.floor(hi * fs);
        const columns = Math.max(1, Math.ceil(plot.w));
        const stride = Math.max(1, Math.ceil((last - first + 1) / columns));
        for (let i = first; i <= last; i += stride) {
          const stop = Math.min(last + 1, i + stride);
          let low = signal[i];
          let high = low;
          for (let j = i + 1; j < stop; j++) {
            low = Math.min(low, signal[j]);
            high = Math.max(high, signal[j]);
          }
          tx = X(i / fs - offset);
          ty = Y(signal[i]);
          if (i === first) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
          if (stride > 1) {
            ctx.lineTo(tx, Y(low));
            ctx.lineTo(tx, Y(high));
            ctx.lineTo(tx, Y(signal[stop - 1]));
          }
        }
        if (first <= last) {
          tx = X(last / fs - offset);
          ty = Y(signal[last]);
          ctx.lineTo(tx, ty);
        }
      }
      ctx.stroke();
      if (tip && tx !== undefined) {
        const alpha = ctx.globalAlpha;
        ctx.globalAlpha = alpha * 0.25;
        motion.dot(ctx, tx, ty, s.label * 0.23);
        ctx.globalAlpha = alpha;
        motion.dot(ctx, tx, ty, s.label * 0.11);
      }
    });
  }

  function stems(s, chart, points, options = {}) {
    const {X, Y, plot, y0, y1} = chart;
    const {growth = 1, base = clamp(0, y0, y1), color = 'blue', dash, tags = false} = options;
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const progress = clamp(p.growth ?? (typeof growth === 'function' ? growth(i, p) : growth), 0, 1);
      if (!progress || p.x < chart.x0 || p.x > chart.x1) continue;
      const x = X(p.x);
      const y = Y(base + (p.y - base) * progress);
      coated(s, plot, ctx => {
        stroke(s, ctx, p.color || color, p.dash || dash);
        motion.line(ctx, x, Y(base), x, y);
        motion.dot(ctx, x, y, s.label * 0.11);
      });
      if ((tags || p.tag !== undefined) && progress > 0.98) {
        const preferable = p.y >= base ? y - s.label * 0.62 : y + s.label * 0.62;
        const top = plot.y + s.label * 0.5;
        const bottom = plot.y + plot.h - s.label * 0.5;
        const otherSide = preferable < top || preferable > bottom;
        const text = p.tag ?? tickText(p.y);
        if (otherSide) {
          label(s, plot, text, x + s.label * 0.2, clamp(y, top, bottom),
            {color: p.color || color, align: 'left'});
        } else {
          label(s, plot, text, x, preferable, {color: p.color || color});
        }
      }
    }
  }

  function curve(s, chart, points, {color = 'blue', dash, width} = {}) {
    coated(s, chart.plot, ctx => {
      stroke(s, ctx, color, dash, width);
      ctx.beginPath();
      for (let i = 0; i < points.length; i++) {
        const p = points[i];
        if (i === 0) ctx.moveTo(chart.X(p.x), chart.Y(p.y));
        else ctx.lineTo(chart.X(p.x), chart.Y(p.y));
      }
      ctx.stroke();
    });
  }


  function shaft(s, box, angle, {color = 'deep'} = {}) {
    coated(s, box, ctx => {
      const r = Math.min(box.w, box.h) * 0.44;
      ctx.translate(box.x + box.w / 2, box.y + box.h / 2);
      ctx.fillStyle = s.pale;
      ctx.strokeStyle = s.line;
      ctx.lineWidth = r * 0.06;
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.96, 0, TAU);
      ctx.fill();
      ctx.stroke();
      ctx.rotate(angle);
      ctx.fillStyle = s.card;
      for (let i = 0; i < 4; i++) {
        ctx.beginPath();
        ctx.arc(r * 0.77 * Math.cos(i * TAU / 4 + TAU / 8), r * 0.77 * Math.sin(i * TAU / 4 + TAU / 8), r * 0.09, 0, TAU);
        ctx.fill();
        ctx.stroke();
      }
      ctx.fillStyle = s[color] || color;
      motion.dot(ctx, 0, 0, r * 0.55);
      ctx.fillStyle = s.orange;
      ctx.fillRect(-r * 0.1, -r * 0.55, r * 0.2, r * 0.32);
    });
  }

  function rounded(ctx, x, y, w, h, r) {
    const q = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + q, y);
    ctx.arcTo(x + w, y, x + w, y + h, q);
    ctx.arcTo(x + w, y + h, x, y + h, q);
    ctx.arcTo(x, y + h, x, y, q);
    ctx.arcTo(x, y, x + w, y, q);
    ctx.closePath();
  }

  function card(s, box, {fill = 'card', line = 'edge', radius = 0.35} = {}) {
    const {ctx} = s;
    ctx.save();
    rounded(ctx, box.x, box.y, box.w, box.h, s.label * radius);
    ctx.fillStyle = s[fill] || fill;
    ctx.fill();
    ctx.strokeStyle = s[line] || line;
    ctx.lineWidth = Math.max(1, s.label * 0.05);
    ctx.stroke();
    ctx.restore();
  }

  function plate(s, text, x, y, {color = 'ink', fill = 'card', alpha = 1} = {}) {
    const {ctx} = s;
    const w = ctx.measureText(text).width + s.label * 0.6;
    const h = s.label * 1.24;
    const left = clamp(x - w / 2, 1, Math.max(1, s.w - w - 1));
    const top = clamp(y - h / 2, 1, Math.max(1, s.h - h - 1));
    ctx.save();
    ctx.globalAlpha *= alpha;
    card(s, {x: left, y: top, w, h}, {fill, radius: 0.25});
    ctx.fillStyle = s[color] || color;
    ctx.textAlign = 'left';
    ctx.fillText(text, left + s.label * 0.3, top + h / 2);
    ctx.restore();
  }

  function phasor(s, box, angle, {magnitude = 1, color = 'blue'} = {}) {
    coated(s, box, ctx => {
      const x = box.x + box.w / 2;
      const y = box.y + box.h / 2;
      const r = Math.min(box.w, box.h) * 0.38;
      const dx = Math.cos(angle);
      const dy = -Math.sin(angle);
      const ex = x + r * magnitude * dx;
      const ey = y + r * magnitude * dy;
      stroke(s, ctx, 'grid', DASH);
      ctx.beginPath();
      ctx.arc(x, y, r, 0, TAU);
      ctx.stroke();
      motion.line(ctx, ex, ey, ex, y);
      stroke(s, ctx, color);
      motion.line(ctx, x, y, ex, ey);
      const head = Math.min(r * 0.28, r * magnitude);
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * (dx - dy * 0.45), ey - head * (dy + dx * 0.45));
      ctx.lineTo(ex - head * (dx + dy * 0.45), ey - head * (dy - dx * 0.45));
      ctx.closePath();
      ctx.fill();
      motion.dot(ctx, ex, y, s.label * 0.1);
    });
  }

  function bracket(s, box, x1, x2, y, text = '') {
    coated(s, box, () => motion.window(s, x1, x2, y));
    if (text) label(s, box, text, (x1 + x2) / 2, y + s.label * 0.93);
  }

  function rings(s, box, t, {x = box.x + box.w / 2, y = box.y + box.h / 2,
    speed = Math.min(box.w, box.h) / 2, period = 0.7, count = 4, color = 'teal'} = {}) {
    coated(s, box, ctx => {
      stroke(s, ctx, color);
      const cycle = loop(t, period);
      for (let i = 0; i < count; i++) {
        const age = cycle + i * period;
        ctx.globalAlpha = 1 - age / (count * period);
        ctx.beginPath();
        ctx.arc(x, y, age * speed, 0, TAU);
        ctx.stroke();
      }
    });
  }

  function sampleDots(s, chart, samples, fs, {until = Infinity, color = 'blue', hollow = false} = {}) {
    coated(s, chart.plot, ctx => {
      stroke(s, ctx, color);
      const radius = s.label * 0.12;
      const first = Math.max(0, Math.ceil(chart.x0 * fs));
      const last = Math.min(samples.length - 1, Math.floor(Math.min(chart.x1, until) * fs));
      for (let i = first; i <= last; i++) {
        ctx.beginPath();
        ctx.arc(chart.X(i / fs), chart.Y(samples[i]), radius, 0, TAU);
        if (hollow) ctx.stroke();
        else ctx.fill();
      }
    });
  }

  function weightsCurve(s, chart, values, {fs = 1, ...options} = {}) {
    trace(s, chart, values, (values.length - 1) / fs, {fs, tip: false, color: 'purple', ...options});
  }

  function flyNumber(s, value, from, to, progress, box = {x: 0, y: 0, w: s.w, h: s.h}) {
    coated(s, box, () => motion.flyNumber(s, value, from, to, progress));
  }

  function tally(s, box, products, since, {gap = 0.45, duration = 0.6, digits = 2} = {}) {
    let sum = 0;
    const to = {x: box.x + box.w / 2, y: box.y + box.h - s.label * 0.6};
    const from = {x: 0, y: box.y + s.label * 0.6};
    for (let i = 0; i < products.length && since >= i * gap + duration; i++) sum += products[i];
    label(s, box, 'Σ  ' + sum.toFixed(digits), to.x, to.y);
    for (let i = 0; i < products.length; i++) {
      if (since < i * gap) break;
      const value = products[i];
      const progress = clamp((since - i * gap) / duration, 0, 1);
      if (progress < 1) {
        from.x = box.x + box.w * ((i % 4) + 0.5) / 4;
        flyNumber(s, (value >= 0 ? '+' : '') + value.toFixed(digits), from, to, progress, box);
      }
    }
    return sum;
  }

  const bearings = new WeakMap();
  function bearing(s, box, sampleIndex, state = 'healthy') {
    if (!bearings.has(s)) bearings.set(s, motion.bearing(s));
    coated(s, box, () => bearings.get(s).draw(sampleIndex, state, box));
  }

  const kit = {
    tone, mix, sample, dft, amplitude, power, density, weights, dense, Records,
    axes, trace, stems, curve, shaft, card, plate, phasor, bracket, label, rings, sampleDots, weightsCurve, tally, bearing,
    ease, ramp, loop, spring, stagger, flyNumber, DASH, DOT_DASH,
  };
  if (commonJS) module.exports = kit;
  else root.DspKit = kit;
})(typeof window === 'undefined' ? globalThis : window);
