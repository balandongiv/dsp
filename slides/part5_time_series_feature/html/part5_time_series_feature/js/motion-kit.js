(() => {
  'use strict';

  const TAU = 2 * Math.PI;
  const SPACING = TAU / 8;
  const CONTACT = Math.PI / 2;
  const CAGE_RATIO = 0.42;
  const mod = (n, m) => ((n % m) + m) % m;
  const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));

  function features(samples) {
    const count = samples.length;
    let sum = 0;
    let squares = 0;
    let peak = 0;
    let abs = 0;
    for (const x of samples) {
      sum += x;
      squares += x * x;
      peak = Math.max(peak, Math.abs(x));
      abs += Math.abs(x);
    }
    const mean = sum / count;
    const rms = Math.sqrt(squares / count);
    let m2 = 0;
    let m3 = 0;
    let m4 = 0;
    for (const x of samples) {
      const d = x - mean;
      const d2 = d * d;
      m2 += d2;
      m3 += d2 * d;
      m4 += d2 * d2;
    }
    const variance = m2 / count;
    const sd = Math.sqrt(variance);
    const skewness = m3 / count / (variance * sd);
    const kurtosis = m4 / count / (variance * variance);
    return {mean, rms, sd, skewness, kurtosis, crestFactor: peak / rms, peak, mav: abs / count};
  }

  const audit = typeof location !== 'undefined' && new URLSearchParams(location.search).has('motion-test')
    ? {issues: new Set(), frames: [], checkLabels: true}
    : null;
  if (audit) window.MotionAudit = audit;

  const artTokens = {
    "navy": "navy",
    "line": "blue-line",
    "mid": "blue-mid",
    "band": "blue-band",
    "pale": "pale",
    "readout": "pale-2",
    "strong": "pale-strong",
    "border": "border",
    "card": "card",
    "accent": "accent",
    "accentSoft": "accent-soft",
    "accentInk": "accent-ink"
  };

  function surface(canvas, {resolution = 1} = {}) {
    const ctx = canvas.getContext('2d');
    const state = {ctx, canvas, w: 0, h: 0, px: 0, boxes: audit ? [] : null, metrics: audit ? new Map() : null};
    function measure({clear = true} = {}) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const px = (window.devicePixelRatio || 1) * resolution;
      if (!w || !h) return false;
      if (w !== state.w || h !== state.h || px !== state.px) {
        Object.assign(state, {w, h, px});
        canvas.width = Math.round(w * px);
        canvas.height = Math.round(h * px);
        const style = getComputedStyle(canvas);
        state.label = parseFloat(style.fontSize);
        state.font = style.fontFamily;
        for (const key of ['ink', 'blue', 'amber', 'grid', 'steel', 'paper']) {
          state[key] = style.getPropertyValue('--motion-' + key).trim();
        }
        state.art = Object.fromEntries(Object.entries(artTokens).map(([key, token]) => [
          key, style.getPropertyValue('--sk-' + token).trim(),
        ]));
        ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
      }
      if (clear) ctx.clearRect(0, 0, w, h);
      ctx.font = '600 ' + state.label + 'px ' + state.font;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      if (state.boxes) state.boxes.length = 0;
      return true;
    }
    return Object.assign(state, {measure});
  }

  function line(ctx, x1, y1, x2, y2) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  function dot(ctx, x, y, radius) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, TAU);
    ctx.fill();
  }


  function label(s, text, x, y, options = {}) {
    const {ctx} = s;
    const {size = s.label, weight = 650, align = 'left', color = s.ink, maxWidth, id = text} = options;
    const font = weight + ' ' + size + 'px ' + s.font;
    if (ctx.font !== font) ctx.font = font;
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.fillStyle = color;
    if (s.boxes && audit.checkLabels) {
      const key = font + '|' + align + '|' + text;
      let m = s.metrics.get(key);
      if (!m) {
        m = ctx.measureText(text);
        if (s.metrics.size >= 2048) s.metrics.clear();
        s.metrics.set(key, m);
      }
      const scale = maxWidth ? Math.min(1, maxWidth / m.width) : 1;
      const box = {
        text: id, l: x - m.actualBoundingBoxLeft * scale, r: x + m.actualBoundingBoxRight * scale,
        t: y - m.actualBoundingBoxAscent, b: y + m.actualBoundingBoxDescent,
      };
      const name = s.canvas.closest('[data-slide-id]')?.dataset.slideId ?? 'scene';
      if (box.l < -0.5 || box.t < -0.5 || box.r > s.w + 0.5 || box.b > s.h + 0.5) {
        audit.issues.add(name + ': clipped “' + id + '”');
      }
      for (const prior of s.boxes) {
        if (box.l < prior.r && box.r > prior.l && box.t < prior.b && box.b > prior.t) {
          audit.issues.add(name + ': “' + id + '” overlaps “' + prior.text + '”');
        }
      }
      s.boxes.push(box);
    }
    if (maxWidth) ctx.fillText(text, x, y, maxWidth);
    else ctx.fillText(text, x, y);
    ctx.textAlign = 'left';
  }

  function rounded(ctx, x, y, w, h, radius, fill, stroke) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, radius);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
  }


  function shape(ctx, path, {fill, stroke, width = 4}) {
    ctx.save();
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.lineWidth = width;
    ctx.beginPath();
    path(ctx);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
    ctx.restore();
  }

  function circle(ctx, x, y, radius, style) {
    shape(ctx, p => p.arc(x, y, radius, 0, TAU), style);
  }

  function card(ctx, art, x, y, w, h, {active = false, radius = 10, width = 2} = {}) {
    shape(ctx, p => p.roundRect(x, y, w, h, radius), {
      fill: active ? art.pale : art.card, stroke: art.border, width,
    });
  }

  function namePlate(ctx, art, x, y, w, h, options) {
    card(ctx, art, x, y, w, h, {radius: h / 4, ...options});
  }

  function block(ctx, art, x, y, w, h, {active = true, event = false, width = 4} = {}) {
    shape(ctx, p => p.roundRect(x, y, w, h, Math.min(w, h, 14) / 4), {
      fill: active ? (event ? art.accentSoft : art.strong) : art.card,
      stroke: event ? art.accent : art.line, width,
    });
  }

  function paperStrip(ctx, art, x, y, w, h) {
    card(ctx, art, x, y, w, h, {radius: 8});
  }

  function scalePan(ctx, art, x, y, w, h, bottom) {
    block(ctx, art, x + w * 0.42, y, w * 0.16, bottom - y);
    block(ctx, art, x, y, w, h);
  }

  // The origin is the hammer's pivot and its resting handle points left.
  function hammer(ctx, art) {
    block(ctx, art, -211, -12, 229, 24);
    block(ctx, art, -235, -28, 77, 56);
    block(ctx, art, -240, 19, 88, 12);
  }

  function person(ctx, art, x, feet, h, {phase = 0, active = true} = {}) {
    const stride = Math.sin(phase) * h * 0.17;
    const bend = Math.abs(stride) * 0.4;
    const hip = feet - h * 0.33;
    shape(ctx, p => {
      p.moveTo(x + stride, feet - (stride < 0 ? bend : 0));
      p.lineTo(x, hip);
      p.lineTo(x - stride, feet - (stride > 0 ? bend : 0));
    }, {stroke: art.navy, width: h * 0.06});
    block(ctx, art, x - h * 0.14, feet - h * 0.66, h * 0.28, h * 0.35, {active, width: h * 0.036});
    shape(ctx, p => {
      p.moveTo(x, feet - h * 0.57);
      p.lineTo(x - stride * 0.4, feet - h * 0.47);
      p.lineTo(x - stride * 0.68, feet - h * 0.38);
    }, {stroke: art.navy, width: h * 0.042});
    const head = feet - h * 0.803;
    circle(ctx, x, head, h * 0.118, {fill: art.card, stroke: art.navy, width: h * 0.035});
    shape(ctx, p => p.arc(x, head, h * 0.119, Math.PI, TAU), {fill: art.navy});
  }

  function hall(ctx, art, x, y, w, h, {active = true} = {}) {
    const roof = y + h * 0.25;
    const floor = y + h * 0.9;
    const width = Math.max(1.5, h * 0.023);
    shape(ctx, p => {
      p.moveTo(x, roof);
      p.lineTo(x + w * 0.47, y);
      p.lineTo(x + w, roof);
      p.lineTo(x + w, floor);
      p.lineTo(x, floor);
      p.closePath();
    }, {fill: active ? art.pale : art.card, stroke: art.line, width});
    shape(ctx, p => {
      p.moveTo(x, roof);
      p.lineTo(x + w, roof);
    }, {stroke: art.line, width: width * 0.68});
    for (const at of [0.12, 0.25, 0.38, 0.51, 0.64, 0.77]) {
      block(ctx, art, x + w * at, y + h * 0.31, w * 0.085, h * 0.14, {active: false, width: width * 0.68});
    }
  }

  function machine(ctx, art, x, y, w, h, angle, {active = true} = {}) {
    const width = Math.max(1.4, h * 0.07);
    block(ctx, art, x, y + h * 0.28, w, h * 0.62, {active, width});
    block(ctx, art, x + w * 0.13, y + h * 0.06, w * 0.63, h * 0.29, {active, width});
    const cx = x + w * 0.45;
    const cy = y + h * 0.44;
    const r = Math.min(h * 0.34, w * 0.21);
    circle(ctx, cx, cy, r, {fill: art.card, stroke: art.navy, width});
    shape(ctx, p => {
      for (let i = 0; i < 3; i++) {
        const at = angle + i * TAU / 3;
        p.moveTo(cx, cy);
        p.lineTo(cx + Math.cos(at) * r * 0.75, cy + Math.sin(at) * r * 0.75);
      }
    }, {stroke: art.line, width});
  }

  function phone(ctx, art, x, y, w, h, {active = false} = {}) {
    const width = w * 0.055;
    shape(ctx, p => p.roundRect(x, y, w, h, w * 0.16), {
      fill: active ? art.pale : art.card, stroke: art.navy, width,
    });
    shape(ctx, p => {
      p.moveTo(x + w * 0.38, y + h * 0.08);
      p.lineTo(x + w * 0.62, y + h * 0.08);
      p.moveTo(x + w * 0.35, y + h * 0.92);
      p.lineTo(x + w * 0.65, y + h * 0.92);
    }, {stroke: art.line, width: width * 0.55});
  }

  function sensor(ctx, art, x, y, w, h, {active = false} = {}) {
    block(ctx, art, x, y, w, h, {active, width: Math.min(w, h) * 0.09});
    circle(ctx, x + w / 2, y + h / 2, Math.min(w, h) * 0.18, {
      fill: active ? art.accent : art.card, stroke: art.line, width: Math.min(w, h) * 0.05,
    });
  }

  function stemPositions(end, count, x, width, visit) {
    const newest = Math.floor(end);
    const phase = end - newest;
    for (let i = 0; i <= count; i++) {
      const index = newest - count + i;
      const at = i - phase + 0.5;
      if (at >= 0 && at < count) visit(mod(index, count), x + at * width / count, count - at);
    }
  }

  function stems(s, {x, y, w, h}, samples, end, {min = -4, max = 4, rails = [], accent, onStem} = {}) {
    const {ctx} = s;
    const ordinate = value => y + h * (max - value) / (max - min);
    const zero = ordinate(0);
    const stroke = Math.max(2, 5 * s.label / 40);
    if (rails.length) {
      const [low, high] = rails;
      ctx.fillStyle = s.art.strong;
      ctx.fillRect(x, ordinate(high), w, ordinate(low) - ordinate(high));
    }
    ctx.lineWidth = stroke * 0.34;
    ctx.strokeStyle = s.grid;
    ctx.beginPath();
    for (const value of [min, ...rails, 0, max]) {
      const at = ordinate(value);
      ctx.moveTo(x, at);
      ctx.lineTo(x + w, at);
    }
    ctx.stroke();
    ctx.lineWidth = stroke;
    ctx.lineCap = 'round';
    for (const highlighted of accent ? [false, true] : [false]) {
      const color = highlighted ? s.amber : s.blue;
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.beginPath();
      stemPositions(end, samples.length, x, w, (index, at) => {
        if (Boolean(accent?.(index)) !== highlighted) return;
        ctx.moveTo(at, zero);
        ctx.lineTo(at, ordinate(samples[index]));
      });
      ctx.stroke();
      ctx.beginPath();
      stemPositions(end, samples.length, x, w, (index, at, age) => {
        if (Boolean(accent?.(index)) !== highlighted) return;
        const valueY = ordinate(samples[index]);
        const radius = stroke * (age < 1 ? 1.8 : 1.45);
        ctx.moveTo(at + radius, valueY);
        ctx.arc(at, valueY, radius, 0, TAU);
      });
      ctx.fill();
    }
    ctx.lineCap = 'butt';
    if (onStem) stemPositions(end, samples.length, x, w, onStem);
  }

  const glitchStart = 4200;
  const glitchLength = 1600;
  const glitchSpan = 1000;
  const glitchSample = sample => glitchStart + mod(sample - glitchStart, glitchLength);

  function envelope(s, samples, box, start, span, {index, max = 26, min = -max, color = s.blue, weight = 5} = {}) {
    const {ctx} = s;
    const columns = Math.min(span, Math.ceil(box.w / Math.max(1, weight * 0.66)));
    const scale = box.h / (max - min);
    const center = box.y + max * scale;
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.beginPath();
    for (let c = 0; c < columns; c++) {
      const from = start + Math.floor(c * span / columns);
      const to = start + Math.floor((c + 1) * span / columns);
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = from; i < to; i++) {
        const value = samples[index ? index(i) : i];
        lo = Math.min(lo, value);
        hi = Math.max(hi, value);
      }
      const x = box.x + (c + 0.5) * box.w / columns;
      ctx.moveTo(x, center - hi * scale);
      ctx.lineTo(x, center - lo * scale);
    }
    ctx.stroke();
  }


  function loopEnvelope(s, records, width, height, start, length, span, background, range = [-26, 26]) {
    const canvas = document.createElement('canvas');
    const px = s.px;
    const rasterWidth = width * length / span;
    canvas.width = Math.ceil(rasterWidth * px) * 2;
    const band = Math.round(height * px);
    canvas.height = band * records.length;
    const ctx = canvas.getContext('2d');
    const scale = canvas.width / (rasterWidth * 2);
    ctx.scale(scale, band / height);
    if (background) {
      ctx.fillStyle = background;
      ctx.fillRect(0, 0, rasterWidth * 2, height * records.length);
      ctx.strokeStyle = s.grid;
      ctx.lineWidth = Math.max(1, s.label * 0.045);
      for (let i = 0; i < records.length; i++) {
        const middle = (i + range[1] / (range[1] - range[0])) * height;
        line(ctx, 0, middle, rasterWidth * 2, middle);
      }
    }
    const color = s.blue;
    const weight = Math.max(2, s.label / 8);
    for (const [i, data] of records.entries()) {
      const y = i * height;
      envelope({...s, ctx}, data, {x: 0, y, w: rasterWidth, h: height}, start, length, {
        color, weight, min: range[0], max: range[1],
      });
      envelope({...s, ctx}, data, {x: rasterWidth, y, w: rasterWidth, h: height}, start, length, {
        color, weight, min: range[0], max: range[1],
      });
    }
    return function draw(box, i, sample) {
      const offset = mod(sample - span + 1 - start, length);
      const sourceX = offset * rasterWidth * scale / length;
      s.ctx.drawImage(canvas, sourceX, i * band, width * scale, band, box.x, box.y, width, height);
    };
  }

  function windowBracket(surface, x1, x2, y, caption = '') {
    const {ctx, ink, label: size} = surface;
    const tick = 0.23 * size;
    ctx.strokeStyle = ink;
    ctx.lineWidth = Math.max(1, size / 20);
    ctx.beginPath();
    ctx.moveTo(x1, y - tick);
    ctx.lineTo(x1, y + tick);
    ctx.lineTo(x2, y + tick);
    ctx.lineTo(x2, y - tick);
    ctx.stroke();
    if (caption) {
      label(surface, caption, (x1 + x2) / 2, y + 0.9 * size, {align: 'center'});
    }
  }

  // end is the sample at the cursor. Older samples wrap within the supplied record.
  const drawLabel = label;

  function recorder(canvas, samples, options = {}) {
    const s = surface(canvas);
    const {
      min = -4, max = 4, span = samples.length, mode = samples.length <= 8 ? 'stems' : 'line',
      unit = 'm/s²', bracket = '', rails = [], ghost, highlighted = () => false,
      markedSamples = [], activeEvent = () => false,
    } = options;

    const raster = mode === 'line' ? document.createElement('canvas').getContext('2d') : null;
    const axes = document.createElement('canvas').getContext('2d');
    let axisLeft;
    let image;
    let pixels;
    let mainColor;
    let ghostColor;

    function pack(color, opacity = 1) {
      raster.fillStyle = color;
      raster.clearRect(0, 0, 1, 1);
      raster.fillRect(0, 0, 1, 1);
      const rgb = raster.getImageData(0, 0, 1, 1).data;
      return (Math.round(opacity * 255) << 24) | (rgb[2] << 16) | (rgb[1] << 8) | rgb[0];
    }

    function draw(end, {visible = span, showTrace = true} = {}) {
      if (!s.measure()) return;
      const {ctx, label, w, h} = s;
      const rebuildAxes = axisLeft === undefined
        || axes.canvas.width !== canvas.width || axes.canvas.height !== canvas.height;
      if (rebuildAxes) axisLeft = Math.max(ctx.measureText('−' + max).width + label * 0.35, label * 1.5);
      const l = axisLeft;
      const r = w - label * 0.36;
      const top = label * (unit ? 1.62 : 0.52);
      const base = h - label * (bracket ? 1.52 : 0.55);
      if (r <= l || base <= top) return;
      const width = r - l;
      const y = v => base - (base - top) * (v - min) / (max - min);
      if (rebuildAxes) {
        ctx.fillStyle = s.ink;
        if (unit) drawLabel(s, unit, 1, label * 0.55);
        ctx.strokeStyle = s.grid;
        ctx.lineWidth = Math.max(1, label / 22);
        line(ctx, l, top, l, base);
        for (const v of [min, 0, max]) {
          if (v < min || v > max || (v === 0 && min === 0)) continue;
          line(ctx, l, y(v), r, y(v));
          if (v || (base - top) / 2 >= label * 0.9) drawLabel(s, String(v).replace('-', '−'), 1, y(v));
        }
        ctx.setLineDash([label / 4, label / 5]);
        for (const v of rails) line(ctx, l, y(v), r, y(v));
        ctx.setLineDash([]);
        if (bracket) windowBracket(s, l, r, base + label * 0.38, bracket);
        axes.canvas.width = canvas.width;
        axes.canvas.height = canvas.height;
        axes.drawImage(canvas, 0, 0);
      } else {
        ctx.drawImage(axes.canvas, 0, 0, w, h);
      }
      if (!showTrace) return;

      const last = Math.floor(end);
      const first = last - span + 1;
      const start = last - clamp(visible, 1, span) + 1;
      ctx.save();
      ctx.beginPath();
      ctx.rect(l - 2, top - 3, width + label * 0.36, base - top + 6);
      ctx.clip();

      const columns = Math.min(span, Math.max(1, Math.round(width * s.px)));
      const rows = Math.max(1, Math.round((base - top) * s.px));
      if (raster) {
        if (raster.canvas.width !== columns || raster.canvas.height !== rows || !image) {
          raster.canvas.width = columns;
          raster.canvas.height = rows;
          image = raster.createImageData(columns, rows);
          pixels = new Uint32Array(image.data.buffer);
          mainColor = pack(s.blue);
          if (ghost) ghostColor = pack(s.steel, 0.42);
        }
        pixels.fill(0);
      }

      function trace(data, color, dots) {
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = Math.max(1, label / (mode === 'stems' ? 14 : 26));
        if (mode === 'stems') {
          for (let i = start; i <= last; i++) {
            const j = mod(i, data.length);
            const x = l + width * (i - first + 0.55) / (span - 0.18);
            const valueY = y(data[j]);
            const accent = dots && highlighted(j);
            ctx.strokeStyle = ctx.fillStyle = accent ? s.amber : color;
            line(ctx, x, y(0), x, valueY);
            dot(ctx, x, valueY, label * (accent ? 0.16 : 0.1));
          }
          return;
        }
        // Draw each column's full range, preserving even a one-sample spike.
        let previous;
        const packed = dots ? mainColor : ghostColor;
        const scale = (rows - 1) / (max - min);
        for (let col = Math.floor((start - first) * columns / span); col < columns; col++) {
          const a = Math.max(start, first + Math.floor(col * span / columns));
          const b = first + Math.floor((col + 1) * span / columns);
          if (a >= b) continue;
          let lo = Infinity;
          let hi = -Infinity;
          for (let i = a, j = mod(a, data.length); i < b; i++) {
            const value = data[j];
            lo = Math.min(lo, value);
            hi = Math.max(hi, value);
            if (++j === data.length) j = 0;
          }
          const topY = clamp(Math.round((max - Math.max(hi, previous ?? hi)) * scale), 0, rows - 1);
          const bottomY = clamp(Math.round((max - Math.min(lo, previous ?? lo)) * scale), 0, rows - 1);
          for (let p = topY * columns + col; p <= bottomY * columns + col; p += columns) pixels[p] = packed;
          previous = data[mod(b - 1, data.length)];
        }
        if (!dots) return;
        raster.putImageData(image, 0, 0);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(raster.canvas, l, top, width, base - top);
        ctx.fillStyle = s.amber;
        for (const j of markedSamples) {
          for (let i = last - mod(last - j, data.length); i >= start; i -= data.length) {
            dot(ctx, l + width * (i - first + 1) / span, y(data[j]), label * 0.14);
          }
        }
        if (options.highlighted && markedSamples.length === 0) {
          for (let i = start; i <= last; i++) {
            const j = mod(i, data.length);
            if (highlighted(j)) dot(ctx, l + width * (i - first + 1) / span, y(data[j]), label * 0.14);
          }
        }
      }

      if (ghost) {
        ctx.globalAlpha = 0.42;
        trace(ghost, s.steel, false);
        ctx.globalAlpha = 1;
      }
      trace(samples, s.blue, true);
      const pointX = mode === 'stems' ? l + width * (span - 0.45) / (span - 0.18) : r;
      const sample = mod(last, samples.length);
      const active = activeEvent(last) || markedSamples.includes(sample) || highlighted(sample);
      ctx.fillStyle = active ? s.amber : s.blue;
      ctx.globalAlpha = 0.25;
      dot(ctx, pointX, y(samples[mod(last, samples.length)]), label * 0.27);
      ctx.globalAlpha = 1;
      dot(ctx, pointX, y(samples[mod(last, samples.length)]), label * 0.13);
      ctx.restore();
    }
    return {draw};
  }

  function bearingAngles(sample) {
    const cage = (sample - 50) * SPACING / 200 + CONTACT;
    const shaft = (cage - CONTACT) / CAGE_RATIO;
    // The outer race is stationary. At contact the spin cancels the ball centre's tangential speed.
    return {shaft, cage, spin: -(cage - CONTACT) / 0.16};
  }

  function bearing(canvas) {
    const s = surface(canvas);
    const paint = bearingPainter();
    return {draw(sample, state) { if (s.measure()) paint(s, sample, state); }};
  }


  function bearingPainter() {
    return function paint(s, sample, state, box = {x: 0, y: 0, w: s.w, h: s.h}) {
      const {ctx, art} = s;
      const radius = Math.min(box.w, box.h) * 0.382;
      const age = mod(sample - 50, 200);
      const hit = state === 'notch' && age < 58;
      const recoil = hit ? Math.exp(-age / 22) : 0;
      const bounce = recoil * 0.19 * Math.cos(age * 0.34);
      const {shaft, cage, spin} = bearingAngles(sample);
      const outline = {stroke: art.navy, width: 0.038};
      ctx.save();
      ctx.translate(box.x + box.w / 2, box.y + box.h / 2);
      ctx.scale(radius, radius);

      ctx.save();
      ctx.translate(0, bounce);
      circle(ctx, 0, 0, 1.28, {...outline, fill: art.strong});
      // The cavity follows the inner race edge, including the missing section.
      const notch = state === 'notch';
      const biteAngle = 0.17;
      shape(ctx, p => {
        p.arc(0, 0, 1.16, CONTACT + (notch ? biteAngle : 0), CONTACT + TAU - (notch ? biteAngle : 0));
        if (notch) {
          p.lineTo(0.105, 1.245);
          p.lineTo(-0.105, 1.245);
          p.closePath();
        }
      }, {...outline, fill: art.card});
      if (notch) {
        shape(ctx, p => {
          p.moveTo(1.16 * Math.sin(biteAngle), 1.16 * Math.cos(biteAngle));
          p.lineTo(0.105, 1.245);
          p.lineTo(-0.105, 1.245);
          p.lineTo(-1.16 * Math.sin(biteAngle), 1.16 * Math.cos(biteAngle));
        }, {stroke: art.accent, width: 0.064});
      }
      if (state === 'rough') {
        shape(ctx, p => p.arc(0, 0, 1.16, CONTACT - 0.76, CONTACT + 0.76), {
          stroke: art.accent, width: 0.052,
        });
      }
      ctx.restore();

      ctx.save();
      ctx.rotate(cage);
      ctx.setLineDash([0.1, 0.065]);
      circle(ctx, 0, 0, 1, {stroke: art.line, width: 0.026});
      ctx.restore();
      for (let i = 0; i < 8; i++) {
        const angle = cage + i * SPACING;
        const atNotch = hit && age < 46 && Math.abs(mod(angle - CONTACT + Math.PI, TAU) - Math.PI) < 0.18;
        const pitch = 1 + (atNotch ? 0.145 * recoil : 0);
        const x = pitch * Math.cos(angle);
        const y = pitch * Math.sin(angle);
        circle(ctx, x, y, 0.16, {...outline, fill: atNotch ? art.accentSoft : art.pale});
        const mark = spin + i * 0.49;
        shape(ctx, p => {
          p.moveTo(x, y);
          p.lineTo(x + Math.cos(mark) * 0.105, y + Math.sin(mark) * 0.105);
        }, {stroke: art.navy, width: 0.024});
      }
      circle(ctx, 0, 0, 0.84, {...outline, fill: art.strong});
      circle(ctx, 0, 0, 0.65, {...outline, fill: art.pale});
      ctx.save();
      ctx.rotate(shaft);
      shape(ctx, p => p.roundRect(-0.055, -0.57, 0.11, 0.23, 0.03), {fill: art.navy});
      ctx.restore();
      if (hit && age < 22) {
        shape(ctx, p => p.arc(0, 0, 1.37 + age * 0.002, CONTACT - 0.19, CONTACT + 0.19), {
          stroke: art.accent, width: 0.058,
        });
      }
      ctx.restore();
    };
  }

  // Coordinates are in the surface's drawing space. The caller supplies the exact displayed value.
  function flyNumber(surface, value, from, to, progress, {lift = 0.5} = {}) {
    const p = clamp(progress, 0, 1);
    const eased = p * p * (3 - 2 * p);
    const {ctx, art, ink, label: size} = surface;
    const x = from.x + (to.x - from.x) * eased;
    const y = from.y + (to.y - from.y) * eased - Math.sin(Math.PI * p) * size * lift;
    const text = String(value);
    ctx.font = '700 ' + size + 'px ' + surface.font;
    const width = ctx.measureText(text).width + size * 0.5;
    namePlate(ctx, art, x - width / 2, y - size * 0.54, width, size * 1.08);
    label(surface, text, x, y, {align: 'center', weight: 700, color: ink});
  }


  // Keep the artwork in a single coordinate system, including on narrow screens.
  function lectureScene(id, draw, setup, wide = false, sceneDepth = 608) {
    let surfaceState;
    let stage;
    let state;
    Scene.register(id, {
      setup(api) {
        if (wide) api.slide.dataset.wideScene = "";
        surfaceState = surface(api.panel.querySelector('[data-scene]'));
        state = setup?.(api) || {};
      },
      step(n, api) {
        stage = n;
        state.step?.(n, api);
      },
      draw(api, time) {
        const s = surfaceState;
        if (!s.measure()) return;
        const {ctx, w, h, art} = s;
        const span = wide ? 1920 : 1000;
        const depth = wide ? sceneDepth : 300;
        const scale = Math.min(w / span, h / depth);
        const width = w / scale;
        const height = h / scale;
        const x = (width - span) / 2;
        const y = (height - depth) / 2;
        const elapsed = api.instantStep ? 10 : time - api.stepStarted;
        let importantRegions = wide ? '[]' : '[[0,0,1,1]]';
        ctx.save();
        ctx.scale(scale, scale);
        ctx.translate(x, y);
        const sheet = {...s, label: 25, w: width, h: height};
        if (s.boxes) {
          sheet.w = span + x;
          sheet.h = depth + y;
        }
        const text = (value, at, level, size = wide ? 36 : 26, align = 'center') => {
          label(sheet, String(value), at, level, {align, size});
        };
        const stroke = (x1, y1, x2, y2, color = art.line, width = 4) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          line(ctx, x1, y1, x2, y2);
        };
        const protect = (...boxes) => {
          importantRegions = JSON.stringify(boxes.map(([l, t, r, b]) =>
            [(l + x) / width, (t + y) / height, (r + x) / width, (b + y) / height]));
        };
        draw({ctx, art, text, stroke, stage, time, elapsed, state, sheet, scale, x, y, protect});
        ctx.restore();
        if (s.canvas.dataset.importantRegions !== importantRegions) {
          s.canvas.dataset.importantRegions = importantRegions;
        }
      },
      dispose() {
        state?.dispose?.();
        state = surfaceState = null;
      },
    });
  }

  function heart(ctx, art, x, y, size, time) {
    const beat = 1 - 0.085 * Math.pow(0.5 + 0.5 * Math.cos(time * TAU), 6);
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(size / 200 * beat, size / 200 * beat);
    const outline = {stroke: art.navy, width: 4};
    for (const x of [-38, 12, 44]) {
      block(ctx, art, x, -93, 24, 70);
    }
    shape(ctx, p => {
      p.moveTo(-20, -16);
      p.bezierCurveTo(-30, -130, 99, -113, 78, -43);
      p.lineTo(54, -40);
      p.bezierCurveTo(61, -85, 14, -80, 10, -15);
      p.closePath();
    }, {...outline, fill: art.strong});
    shape(ctx, p => {
      p.moveTo(-5, -32);
      p.bezierCurveTo(-90, -98, -116, 12, -52, 45);
      p.quadraticCurveTo(-10, 80, 53, 94);
      p.bezierCurveTo(105, 12, 67, -83, -5, -32);
    }, {...outline, fill: art.pale});
    shape(ctx, p => {
      p.moveTo(-5, -32);
      p.quadraticCurveTo(-18, 23, 53, 94);
      p.bezierCurveTo(105, 12, 67, -83, -5, -32);
    }, {fill: art.strong, stroke: art.line, width: 3});
    shape(ctx, p => {
      p.moveTo(4, -30);
      p.quadraticCurveTo(21, 5, 46, 67);
      p.moveTo(18, 0);
      p.lineTo(48, -13);
      p.moveTo(27, 23);
      p.lineTo(4, 30);
    }, {stroke: art.accent, width: 5});
    ctx.restore();
  }

  function sampleControls({slide}, options, change) {
    const strip = slide.querySelector('.house-controls');
    const buttons = options.map((name, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'sample-choice';
      button.textContent = name;
      button.onclick = () => {
        buttons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
        change(index);
      };
      strip.append(button);
      return button;
    });
    buttons[0].click();
    return () => buttons.forEach(button => button.remove());
  }


  // Replay one record periodically. The event and both bracket edges share its clock.
  function glitchReplay(sheet, state, box, time, span) {
    const {ctx, art, px} = sheet;
    const {x, y, w, h} = box;
    const samples = Signals.glitch;
    const offset = mod(time / 5, 1);
    const event = mod(0.5 - offset, 1);
    if (!state.trace || state.trace.px !== px) {
      const canvas = document.createElement('canvas');
      canvas.width = Math.ceil(1000 * px);
      canvas.height = Math.ceil(150 * px);
      const raster = canvas.getContext('2d');
      raster.scale(canvas.width / 1000, canvas.height / 150);
      envelope({...sheet, ctx: raster}, samples, {x: 0, y: 0, w: 1000, h: 150}, 0, samples.length, {
        min: -8, max: 25, weight: 3,
      });
      state.trace = {canvas, px};
    }
    const image = state.trace.canvas;
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    ctx.drawImage(image, x - w * offset, y, w, h);
    ctx.drawImage(image, x + w * (1 - offset), y, w, h);
    const radius = span / 2;
    for (const center of [event - 1, event, event + 1]) {
      const left = x + w * (center - radius);
      const right = x + w * (center + radius);
      if (left > x + w || right < x) continue;
      ctx.strokeStyle = art.navy;
      ctx.lineWidth = 3;
      ctx.strokeRect(left, y, right - left, h);
    }
    ctx.strokeStyle = art.accent;
    ctx.lineWidth = 4;
    line(ctx, x + w * event, y, x + w * event, y + h * 25 / 33);
    ctx.restore();
    return event;
  }

  function recordTrace(sheet, state, box, start, count) {
    const key = [box.w, box.h, start, count].join(':');
    if (!state.rasters) state.rasters = new Map();
    if (!state.rasters.has(key)) {
      const canvas = document.createElement('canvas');
      canvas.width = box.w;
      canvas.height = box.h;
      const ctx = canvas.getContext('2d');
      const bounds = {...box, x: 0, y: 0};
      envelope({...sheet, ctx}, Signals.glitch, bounds, start, count, {min: -8, max: 25, weight: 3});
      if (state.rasters.size > 3) state.rasters.clear();
      state.rasters.set(key, canvas);
    }
    sheet.ctx.drawImage(state.rasters.get(key), box.x, box.y);
  }

  function wideScene(id, draw, setup, depth) {
    lectureScene(id, draw, setup, true, depth);
  }

  function luggage(ctx, art, x, y, event) {
    const fill = event ? art.accentSoft : art.strong;
    const edge = event ? art.accentInk : art.navy;
    rounded(ctx, x - 23, y - 150, 46, 34, 9, art.card, edge);
    rounded(ctx, x - 48, y - 130, 96, 118, 14, fill, edge);
    rounded(ctx, x - 36, y - 92, 72, 61, 10, art.card, edge);
    ctx.strokeStyle = edge;
    ctx.lineWidth = 3;
    line(ctx, x - 36, y - 74, x + 36, y - 74);
    line(ctx, x + 20, y - 74, x + 20, y - 62);
    for (const dx of [-29, 29]) circle(ctx, x + dx, y - 7, 7, {fill: edge});
  }


  function rotor(ctx, art, x, y, radius, angle, blades = 6) {
    circle(ctx, x, y, radius, {fill: art.card, stroke: art.navy, width: 5});
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    for (let i = 0; i < blades; i++) {
      shape(ctx, p => {
        p.moveTo(0, -radius * .18);
        p.quadraticCurveTo(radius * .6, -radius * .42, radius * .26, -radius * .82);
        p.lineTo(-radius * .08, -radius * .81);
        p.quadraticCurveTo(radius * .18, -radius * .52, -radius * .10, -radius * .20);
        p.closePath();
      }, {fill: art.strong, stroke: art.line, width: 3});
      ctx.rotate(TAU / blades);
    }
    circle(ctx, 0, 0, radius * .21, {fill: art.band, stroke: art.navy, width: 4});
    ctx.restore();
  }

  function motorTrace(ctx, art, {left, right, y, amplitude, time, speed = 110, dots = false}) {
    const gap = 27;
    const phase = x => 2.1 * (time - (right - x) / speed);
    const value = x => {
      const a = phase(x);
      return y - amplitude * (.72 * Math.sin(a) + .28 * Math.sin(3 * a + .6));
    };
    shape(ctx, p => {
      p.moveTo(left, value(left));
      for (let x = left + 4; x < right; x += 4) p.lineTo(x, value(x));
      p.lineTo(right, value(right));
    }, {stroke: art.mid, width: 5});
    if (dots) {
      shape(ctx, p => {
        for (let x = right; x >= left; x -= gap) {
          const y = value(x);
          p.moveTo(x + 7, y);
          p.arc(x, y, 7, 0, TAU);
        }
      }, {fill: art.navy});
    }
    return value;
  }

  // Profile figure, with its pivot at the floor, so it can also rest on its back.
  function profilePerson(ctx, art, x, floor, height, options = {}) {
    const {face = 1, phase = 0, turn = 0, reach = 0, hearing = false, coat = false} = options;
    ctx.save();
    ctx.translate(x, floor);
    ctx.rotate(turn);
    ctx.scale(face * height / 480, height / 480);
    const stride = 43 * Math.sin(phase);
    for (const side of [-1, 1]) {
      const foot = side * stride + (side === 1 ? 14 : -15);
      const lift = Math.max(0, side * Math.cos(phase)) * Math.abs(stride) * .35;
      shape(ctx, p => {
        p.moveTo(-8 * side, -180);
        p.quadraticCurveTo(foot * .65, -92, foot, -18 - lift);
      }, {stroke: side === 1 ? art.navy : art.line, width: 35});
      rounded(ctx, foot - 16, -24 - lift, 48, 23, 10, art.navy);
    }
    shape(ctx, p => {
      p.moveTo(-20, -310);
      p.lineTo(-10 - reach * .25, -255);
      p.lineTo(22 + reach * .76, -231);
    }, {stroke: art.line, width: 27});
    rounded(ctx, -13, -393, 30, 58, 11, art.card, art.navy);
    shape(ctx, p => {
      p.moveTo(-16, -355);
      p.bezierCurveTo(-57, -343, -67, -305, -58, -239);
      p.lineTo(-50, -178);
      p.lineTo(53, -178);
      p.lineTo(55, -286);
      p.quadraticCurveTo(50, -337, 17, -353);
      p.closePath();
    }, {fill: coat ? art.card : art.strong, stroke: art.navy, width: 5});
    rounded(ctx, 19, -282, 30, 31, 4, art.pale, art.line);
    shape(ctx, p => {
      p.moveTo(6, -318);
      p.quadraticCurveTo(24 + reach * .36, -280, 12 + reach * .58, -259);
      p.lineTo(43 + reach, -254);
    }, {stroke: coat ? art.line : art.band, width: 31});
    circle(ctx, 45 + reach, -254, 13, {fill: art.card, stroke: art.navy, width: 3});
    shape(ctx, p => {
      p.moveTo(-40, -414);
      p.bezierCurveTo(-55, -487, 48, -492, 42, -424);
      p.lineTo(55, -409);
      p.lineTo(42, -401);
      p.quadraticCurveTo(44, -366, 14, -372);
      p.quadraticCurveTo(-22, -375, -34, -390);
      p.closePath();
    }, {fill: art.card, stroke: art.navy, width: 5});
    shape(ctx, p => {
      p.moveTo(-38, -400);
      p.bezierCurveTo(-83, -481, 21, -501, 45, -452);
      p.quadraticCurveTo(20, -460, -6, -433);
      p.lineTo(-22, -407);
      p.closePath();
    }, {fill: art.navy});
    circle(ctx, 29, -424, 4, {fill: art.navy});
    if (hearing) {
      shape(ctx, p => p.arc(-2, -424, 47, 3.18, 5.1), {stroke: art.band, width: 10});
      rounded(ctx, -24, -437, 26, 41, 10, art.mid, art.navy);
    }
    ctx.restore();
  }

  function markedBearing(ctx, art, x, y, r, angle, mark, active = false) {
    circle(ctx, x, y, r, {fill: active ? art.accentSoft : art.strong, stroke: art.navy, width: 5});
    circle(ctx, x, y, r * .81, {fill: art.card, stroke: art.line, width: 4});
    for (let i = 0; i < 8; i++) {
      const at = angle + i * TAU / 8;
      circle(ctx, x + r * .66 * Math.cos(at), y + r * .66 * Math.sin(at), r * .12,
        {fill: art.pale, stroke: art.navy, width: 3});
    }
    circle(ctx, x, y, r * .47, {fill: art.strong, stroke: art.navy, width: 4});
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    for (let i = 0; i < mark; i++) {
      const lx = r * (i - (mark - 1) / 2) * .18;
      rounded(ctx, lx - r * .04, -r * .26, r * .08, r * .52, 4, active ? art.accentInk : art.navy);
    }
    ctx.restore();
  }

  const kit = {
    rotor, motorTrace, profilePerson, markedBearing,
    wideScene, luggage, recordTrace,
    glitchReplay,
    lectureScene, heart, sampleControls,
    features, surface, label, rounded, recorder, window: windowBracket, bearing, bearingPainter,
    bearingAngles, flyNumber, line, dot, stems, stemPositions, envelope, glitchStart, glitchLength, glitchSpan,
    glitchSample, loopEnvelope, clamp, mod, audit, shape, circle, card, namePlate, block, paperStrip,
    scalePan, hammer, person, hall, machine, phone, sensor,
  };
  if (typeof module === 'object' && module.exports) module.exports = kit;
  if (typeof window !== 'undefined') window.MotionKit = kit;
})();

/* Part 5 b03s — the event record and value colours shared by these scenes. */
globalThis.WindowExamples = (() => {
  const event = Object.freeze([0, 0, 0, 4, 4, 0, 0, 0]);
  const centre = Object.freeze([-2, -1, 1, 2]);
  const colours = ['#26367d', '#3976c7', '#9dbde3', '#ce6519'];
  const signed = value => value < 0 ? '−' + -value : value > 0 ? '+' + value : '0';
  const limit = value => MotionKit.clamp(value, 0, 1);
  const ease = value => {
    const t = limit(value);
    return t * t * (3 - 2 * t);
  };
  const mix = (from, to, t) => from + (to - from) * t;
  const box = (ctx, art, x, y, w, h, fill = art.card, line = art.line, r = 10) => {
    MotionKit.rounded(ctx, x, y, w, h, r, fill, line);
  };
  const circle = (ctx, x, y, r, fill) => {
    ctx.fillStyle = fill;
    MotionKit.dot(ctx, x, y, r);
  };
  function trace(scene, {offset = 0, top = 148, zero = 442, split = 0, accent = true} = {}) {
    const {ctx, art, text, stroke} = scene;
    const x = i => 280 + i * 202 + (i < 4 ? -split : split);
    const grid = [4, 2, 0, -1];
    const y = value => zero - value * (zero - top) / 4;
    for (const level of grid) {
      const ink = level ? art.border : art.navy;
      const at = y(level);
      stroke(193 - split, at, 987 - split, at, ink, level ? 2 : 4);
      stroke(987 + split, at, 1766 + split, at, ink, level ? 2 : 4);
      text(level < 0 ? '−1' : level, 153 - split, at, 38);
    }
    const head = 280 + offset * 202;
    const cursor = x(Math.floor(offset)) + (offset % 1) * 202;
    if (cursor < 1765) {
      ctx.save();
      ctx.globalAlpha = .67;
      box(ctx, art, cursor - 14, top + 16, 28, zero - top - 8, art.strong, null, 5);
      ctx.globalAlpha = 1;
      ctx.setLineDash([9, 12]);
      stroke(cursor, top + 18, cursor, zero + 6, art.line, 4);
      ctx.restore();
    }
    for (const [index, value] of event.entries()) {
      const at = x(index);
      const color = value && accent ? art.accent : art.line;
      const radius = 12 + 5 * Math.max(0, 1 - Math.abs(head - 280 - index * 202) / 150);
      stroke(at, zero, at, y(value), color, 8);
      circle(ctx, at, y(value), radius, color);
      text(index + 1, at, y(-1) + 32, 38);
    }
    return x;
  }
  return {event, centre, colours, signed, limit, ease, mix, box, circle, trace};
})();
/* b04s start */
(() => {
  'use strict';

  const kit = typeof module === 'object' && module.exports ? module.exports : window.MotionKit;

  function ease(value) {
    const t = kit.clamp(value, 0, 1);
    return t * t * (3 - 2 * t);
  }

  function recordScene(id, draw) {
    let sheet;
    let state;
    let stage;

    Scene.register(id, {
      setup(api) {
        sheet = kit.surface(api.panel.querySelector('[data-scene]'));
        state = {api, starts: new Map(), width: 0, height: 0};
      },
      step(next) {
        stage = next;
      },
      draw(api, time) {
        if (!sheet.measure()) return;
        const {ctx, art, w, h} = sheet;
        const scale = Math.min(w / 1920, h / 608);
        const width = w / scale;
        const height = h / scale;
        const x = (width - 1920) / 2;
        const y = (height - 608) / 2;
        const reading = api.reading();
        const beat = (api.instantStep ? 8 : time / 0.27) + (reading ? 16 : 0);
        const elapsed = (api.instantStep ? 10 : time - api.stepStarted) + (reading ? 10 : 0);
        for (const step of state.starts.keys()) {
          if (stage < step || time < state.starts.get(step)) state.starts.delete(step);
        }
        const after = step => {
          if (stage < step) return 0;
          if (time === 0 || !state.starts.has(step)) state.starts.set(step, time);
          return api.instantStep || reading ? elapsed : time - state.starts.get(step);
        };
        const panel = {...sheet, w: width, h: height};
        const text = (value, left, top, size = 36, align = 'center') => {
          kit.label(panel, String(value), left, top, {align, size});
        };
        const stroke = (x1, y1, x2, y2, color = art.line, width = 4) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          kit.line(ctx, x1, y1, x2, y2);
        };
        const protect = (...boxes) => {
          if (state.width === w && state.height === h) return;
          sheet.canvas.dataset.importantRegions = JSON.stringify(boxes.map(([l, t, r, b]) =>
            [(l + x) / width, (t + y) / height, (r + x) / width, (b + y) / height]));
          state.width = w;
          state.height = h;
        };
        ctx.save();
        ctx.scale(scale, scale);
        ctx.translate(x, y);
        draw({ctx, art, text, stroke, stage, time, elapsed, state, beat, after, protect});
        ctx.restore();
      },
      dispose() {
        sheet = state = null;
      },
    });
  }

  function windowPoints(beat, left, width, count, rolling = false) {
    const step = width / count;
    return Array.from({length: count}, (_, i) => {
      const age = beat - i;
      if (rolling && beat >= count) {
        const position = kit.mod(i + 0.5 - (beat - count) * 0.64, count);
        return {x: left + step * position, visible: true};
      }
      const travel = 1 - ease(age);
      const feed = Math.min(1, Math.max(0, age));
      // Once acquired, samples advance alongside the repeating scan.
      const drift = rolling ? 0 : 15 * Math.cos(Math.PI * beat / count);
      return {x: left + step * (i + 0.5) + travel * 0.35 * step + drift, visible: feed > 0};
    });
  }

  function drawStem(scene, x, zero, tip, active = false) {
    const {ctx, art, stroke} = scene;
    const ink = active ? art.accent : art.mid;
    stroke(x, zero, x, tip, ink, 6);
    kit.circle(ctx, x, tip, active ? 12 : 8, {fill: ink, stroke: art.card, width: 2});
  }

  function dashed(scene, x1, y1, x2, y2, color, width = 4) {
    const {ctx, stroke} = scene;
    ctx.save();
    ctx.setLineDash([13, 9]);
    stroke(x1, y1, x2, y2, color, width);
    ctx.restore();
  }

  function axis(scene, left, right, y, values) {
    const {art, stroke, text} = scene;
    stroke(left, y(values[0]), left, y(values.at(-1)), art.navy, 5);
    for (const value of values) {
      stroke(left - 9, y(value), left, y(value), art.navy, 5);
      stroke(left, y(value), right, y(value), art.border, 2);
      text(String(value).replace('-', '−'), left - 20, y(value), 36, 'right');
    }
  }

  function measure(scene, x, y1, y2, color, width = 5) {
    const {stroke} = scene;
    stroke(x, y1, x, y2, color, width);
    stroke(x - 12, y1, x + 12, y1, color, width);
    stroke(x - 12, y2, x + 12, y2, color, width);
  }

  Object.assign(kit, {b04s: {ease, recordScene, windowPoints, drawStem, dashed, axis, measure}});
})();
/* b04s end */

/* b05s start */
(() => {
  'use strict';

  const kit = typeof module === 'object' && module.exports ? module.exports : window.MotionKit;
  const blend = (a, b, t) => a + (b - a) * t;
  const smooth = value => {
    const t = kit.clamp(value, 0, 1);
    return t * t * (3 - 2 * t);
  };

  function record(id, draw) {
    let sheet;
    let step;
    let previous = 0;
    let starts;
    let top;
    let viewHeight;
    Scene.register(id, {
      setup({panel}) {
        sheet = kit.surface(panel.querySelector('[data-scene]'));
        starts = new Map();
        const style = getComputedStyle(panel.closest('.pilot'));
        top = Number(style.getPropertyValue('--b05s-start')) || 0;
        const bottom = Number(style.getPropertyValue('--b05s-end')) || 640;
        viewHeight = bottom - top;
        previous = 0;
      },
      step(next, api) {
        if (!api.stepStarted || next < previous) starts.clear();
        for (let i = 1; i <= next; i++) {
          if (!starts.has(i)) starts.set(i, api.stepStarted);
        }
        step = next;
        previous = next;
      },
      draw(api, time) {
        if (!sheet.measure()) return;
        const {ctx, art, w, h, canvas} = sheet;
        const scale = Math.min(w / 1704, h / viewHeight);
        const dx = (w - scale * 1704) / 2;
        const dy = (h - scale * viewHeight) / 2 - top * scale;
        const panel = {...sheet, w: 1704, h: 640};
        const settled = api.reading() || api.instantStep;
        const age = n => step < n ? -1 : settled ? 12 + time : time - starts.get(n);
        const line = (x, y, x2, y2, color = art.navy, width = 5) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          kit.line(ctx, x, y, x2, y2);
        };
        const dash = (x, y, x2, y2, color, width = 5) => {
          ctx.save();
          ctx.setLineDash([16, 12]);
          line(x, y, x2, y2, color, width);
          ctx.restore();
        };
        const dot = (x, y, color = art.line, r = 9) => {
          kit.circle(ctx, x, y, r, {fill: color});
        };
        const label = (value, x, y, options = {}) => {
          const {size = 40, align = 'center', ...style} = options;
          kit.label(panel, String(value), x, y, {size, align, ...style});
        };
        const stem = (x, base, y, active = false) => {
          const ink = active ? art.accent : art.blue || art.line;
          line(x, base, x, y, ink, 6);
          dot(x, y, ink, active ? 11 : 8);
        };
        const card = (x, y, width, height, fill = art.card) => {
          kit.rounded(ctx, x, y, width, height, 12, fill, art.border);
        };
        const protect = (...rects) => {
          const regions = JSON.stringify(rects.map(([l, t, r, b]) => [
            (dx + l * scale) / w, (dy + t * scale) / h, (dx + r * scale) / w, (dy + b * scale) / h,
          ]));
          if (canvas.dataset.importantRegions !== regions) canvas.dataset.importantRegions = regions;
        };
        ctx.save();
        ctx.translate(dx, dy);
        ctx.scale(scale, scale);
        ctx.lineCap = 'round';
        draw({ctx, art, step, time, age, settled, line, dash, dot, label, stem, card, protect});
        ctx.restore();
      },
      dispose() {
        sheet = starts = null;
      },
    });
  }

  function sampleSlots(count, left, right, time, visit, beat = .33) {
    const width = (right - left) / count;
    const elapsed = time / beat;
    const phase = elapsed % count;
    for (let i = 0; i < count; i++) {
      const x = left + (i + .5) * width;
      visit(i, x, Math.min(1, Math.max(0, elapsed - i)), Math.abs(phase - i - .5) < .5);
    }
    return left + phase * width;
  }

  function ticks(scene, values, y, x, end) {
    for (const v of values) {
      scene.line(x, y(v), end, y(v), v ? scene.art.border : scene.art.navy, v ? 3 : 5);
      scene.label(String(v).replace('-', '−'), x - 25, y(v), {align: 'right'});
    }
    scene.line(x, y(values[0]), x, y(values.at(-1)));
  }

  function bracket(scene, x, a, b, ink = scene.art.accent) {
    scene.line(x, a, x, b, ink);
    scene.line(x - 14, a, x + 14, a, ink);
    scene.line(x - 14, b, x + 14, b, ink);
  }

  function quartile(sorted, p) {
    const rank = p * (sorted.length - 1);
    const index = Math.floor(rank);
    return blend(sorted[index], sorted[Math.ceil(rank)], rank - index);
  }

  function robust(values) {
    const sorted = values.toSorted((a, b) => a - b);
    const median = quartile(sorted, .5);
    const distances = values.map(v => Math.abs(v - median));
    const ranked = distances.toSorted((a, b) => a - b);
    const lower = quartile(sorted, .25);
    const upper = quartile(sorted, .75);
    return {median, distances, ranked, lower, upper, mad: quartile(ranked, .5), iqr: upper - lower};
  }

  kit.b05s = {record, sampleSlots, ticks, bracket, smooth, blend, robust, quartile};
})();
/* b05s end */

/* b07s start */
(() => {
  'use strict';
  const kit = typeof module === 'object' && module.exports ? module.exports : window.MotionKit;
  const unit = v => kit.clamp(v, 0, 1);
  const mix = (a, b, t) => a + (b - a) * unit(t);

  function crossings(samples) {
    let previous = 0;
    const cuts = [];
    samples.forEach((value, i) => {
      if (!value) return;
      if (previous * value < 0) cuts.push(i);
      previous = value;
    });
    return cuts;
  }

  function scores(samples) {
    return samples.map((v, i) => i && i < samples.length - 1
      ? v * v - samples[i - 1] * samples[i + 1] : null);
  }

  function hjorth(samples) {
    const diff = values => values.slice(1).map((v, i) => v - values[i]);
    const steps = diff(samples);
    const sd = values => kit.features(values).sd;
    const mobility = sd(steps) / sd(samples);
    return [mobility, sd(diff(steps)) / sd(steps) / mobility];
  }

  function scene(id, width, height, phoneHeight, draw) {
    let sheet;
    let stage;
    Scene.register(id, {
      setup(api) {
        sheet = kit.surface(api.panel.querySelector('[data-scene]'));
      },
      step(n) {
        stage = n;
      },
      draw(api, t) {
        if (!sheet.measure()) return;
        const {ctx, art, w, h} = sheet;
        const phone = api.reading();
        const W = phone ? 850 : width;
        const H = phone ? phoneHeight : height;
        const scale = Math.min(w / W, h / H);
        const dx = (w - W * scale) / 2;
        const dy = (h - H * scale) / 2;
        sheet.canvas.dataset.importantRegions = JSON.stringify([[dx / w, dy / h, 1 - dx / w, 1 - dy / h]]);
        const time = t + (phone || api.instantStep ? 5 : 0);
        const age = phone || api.instantStep ? 5 : t - api.stepStarted;
        const label = (value, x, y, size = 40, align = 'center') => {
          ctx.save();
          ctx.setTransform(sheet.canvas.width / w, 0, 0, sheet.canvas.height / h, 0, 0);
          kit.label(sheet, String(value), dx + x * scale, dy + y * scale,
            {size: Math.max(phone ? 13 : 0, size * scale), align});
          ctx.restore();
        };
        const line = (x, y, u, v, ink = art.navy, weight = 5) => {
          ctx.strokeStyle = ink;
          ctx.lineWidth = weight;
          kit.line(ctx, x, y, u, v);
        };
        const dot = (x, y, ink = art.mid, radius = 10) => {
          ctx.fillStyle = ink;
          kit.dot(ctx, x, y, radius);
        };
        const box = (x, y, a, b, fill = art.pale, ink = art.line) => {
          ctx.lineWidth = 4;
          kit.rounded(ctx, x, y, a, b, 10, fill, ink);
        };
        ctx.save();
        ctx.translate(dx, dy);
        ctx.scale(scale, scale);
        ctx.lineCap = ctx.lineJoin = 'round';
        draw({ctx, art, W, H, phone, time, age, stage, label, line, dot, box});
        ctx.restore();
      },
      dispose() {
        sheet = null;
      },
    });
  }

  kit.b07s = {scene, crossings, scores, hjorth, mix, unit};
})();
/* b07s end */
