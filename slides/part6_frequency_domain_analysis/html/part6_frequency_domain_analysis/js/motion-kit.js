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

  function surface(canvas) {
    const ctx = canvas.getContext('2d');
    const state = {ctx, w: 0, h: 0, px: 0};
    function measure() {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const px = window.devicePixelRatio || 1;
      if (!w || !h) return false;
      if (w !== state.w || h !== state.h || px !== state.px) {
        Object.assign(state, {w, h, px});
        canvas.width = Math.round(w * px);
        canvas.height = Math.round(h * px);
        const style = getComputedStyle(canvas);
        const desktopScale = 40 * (window.innerWidth || 0) / 1920;
        state.label = Math.max(14, desktopScale, parseFloat(style.fontSize) || 14);
        state.font = style.fontFamily;
        for (const key of ['ink', 'blue', 'orange', 'purple', 'teal', 'grey', 'amber', 'grid', 'steel', 'paper',
          'line', 'mid', 'deep', 'pale', 'sky', 'card', 'edge', 'soft']) {
          state[key] = style.getPropertyValue('--motion-' + key).trim();
        }
        ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
      }
      ctx.clearRect(0, 0, w, h);
      ctx.font = '600 ' + state.label + 'px ' + state.font;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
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

  function windowBracket(surface, x1, x2, y, label = '') {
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
    if (label) {
      ctx.fillStyle = ink;
      ctx.textAlign = 'center';
      ctx.fillText(label, (x1 + x2) / 2, y + 0.9 * size);
      ctx.textAlign = 'left';
    }
  }

  // end is the sample at the cursor. Older samples wrap within the supplied record.
  function recorder(canvas, samples, options = {}) {
    const s = surface(canvas);
    const {
      min = -4, max = 4, span = samples.length, mode = samples.length <= 8 ? 'stems' : 'line',
      unit = 'm/s²', bracket = '', rails = [], ghost, highlighted = () => false, activeEvent = () => false,
    } = options;

    function draw(end, {visible = span, showTrace = true} = {}) {
      if (!s.measure()) return;
      const {ctx, label, w, h} = s;
      const l = Math.max(ctx.measureText('−' + max).width + label * 0.35, label * 1.5);
      const r = w - label * 0.36;
      const top = label * 1.23;
      const base = h - label * (bracket ? 1.66 : 0.55);
      if (r <= l || base <= top) return;
      const width = r - l;
      const y = v => base - (base - top) * (v - min) / (max - min);
      ctx.fillStyle = s.ink;
      ctx.fillText(unit, 0, label * 0.5);
      ctx.strokeStyle = s.grid;
      ctx.lineWidth = Math.max(1, label / 22);
      line(ctx, l, top, l, base);
      for (const v of [min, 0, max]) {
        if (v < min || v > max || (v === 0 && min === 0)) continue;
        line(ctx, l, y(v), r, y(v));
        ctx.fillText(String(v).replace('-', '−'), 0, y(v));
      }
      ctx.setLineDash([label / 4, label / 5]);
      for (const v of rails) line(ctx, l, y(v), r, y(v));
      ctx.setLineDash([]);
      if (bracket) windowBracket(s, l, r, base + label * 0.38, bracket);
      if (!showTrace) return;

      const last = Math.floor(end);
      const first = last - span + 1;
      const start = last - clamp(visible, 1, span) + 1;
      ctx.save();
      ctx.beginPath();
      ctx.rect(l - 2, top - 3, width + label * 0.36, base - top + 6);
      ctx.clip();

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
        const columns = Math.min(span, Math.max(1, Math.round(width * s.px)));
        ctx.beginPath();
        let previousY;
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
          const x = l + width * (col + 1) / columns;
          const yHi = y(hi);
          const yLo = y(lo);
          ctx.moveTo(x, yHi);
          ctx.lineTo(x, Math.max(yHi + 0.5, yLo));
          if (previousY !== undefined) {
            ctx.moveTo(x - width / columns, previousY);
            ctx.lineTo(x, Math.min(yLo, Math.max(yHi, previousY)));
          }
          previousY = y(data[mod(b - 1, data.length)]);
        }
        ctx.stroke();
        if (dots && options.highlighted) {
          for (let i = start; i <= last; i++) {
            const j = mod(i, data.length);
            if (!highlighted(j)) continue;
            ctx.fillStyle = s.amber;
            dot(ctx, l + width * (i - first + 1) / span, y(data[j]), label * 0.14);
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
      const active = activeEvent(last) || highlighted(mod(last, samples.length));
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
    const ownsSurface = typeof canvas.getContext === 'function';
    const s = ownsSurface ? surface(canvas) : canvas;
    function draw(sample, state = 'healthy', box = s) {
      if (ownsSurface && !s.measure()) return;
      const {ctx} = s;
      const {x = 0, y = 0, w, h} = box;
      if (w <= 0 || h <= 0) return;
      const radius = Math.min(w, h) * 0.385;
      const age = mod(sample - 50, 200);
      const hit = state === 'notch' && age < 58;
      const envelope = hit ? Math.exp(-age / 15) : 0;
      const {shaft, cage, spin} = bearingAngles(sample);
      ctx.save();
      ctx.translate(x + w / 2, y + h * 0.49);
      ctx.scale(radius, radius);

      ctx.save();
      ctx.translate(0, envelope * 0.048 * Math.cos(age * 0.7));
      ctx.fillStyle = s.pale;
      ctx.beginPath();
      ctx.arc(0, 0, 1.29, 0, TAU);
      ctx.arc(0, 0, 1.16, 0, TAU, true);
      ctx.fill();
      ctx.strokeStyle = s.line;
      ctx.lineWidth = 0.03;
      for (const ring of [1.29, 1.16]) {
        ctx.beginPath();
        ctx.arc(0, 0, ring, 0, TAU);
        ctx.stroke();
      }
      if (state === 'notch' || state === 'rough') {
        ctx.strokeStyle = s.amber;
        ctx.lineWidth = state === 'notch' ? 0.075 : 0.052;
        ctx.beginPath();
        const half = state === 'notch' ? 0.085 : 0.76;
        ctx.arc(0, 0, 1.17, CONTACT - half, CONTACT + half);
        ctx.stroke();
        if (state === 'notch') {
          ctx.fillStyle = s.paper;
          ctx.beginPath();
          ctx.moveTo(-0.092, 1.125);
          ctx.lineTo(-0.047, 1.214);
          ctx.lineTo(0.038, 1.22);
          ctx.lineTo(0.092, 1.125);
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.restore();

      ctx.save();
      ctx.rotate(cage);
      ctx.strokeStyle = s.steel;
      ctx.lineWidth = 0.043;
      ctx.setLineDash([0.11, 0.049]);
      ctx.beginPath();
      ctx.arc(0, 0, 1, 0, TAU);
      ctx.stroke();
      ctx.restore();

      for (let i = 0; i < 8; i++) {
        const angle = cage + i * SPACING;
        const atNotch = Math.abs(mod(angle - CONTACT + Math.PI, TAU) - Math.PI) < 0.12;
        const pitch = 1 + (atNotch ? 0.085 * envelope : 0);
        ctx.save();
        ctx.translate(pitch * Math.cos(angle), pitch * Math.sin(angle));
        ctx.fillStyle = s.card;
        dot(ctx, 0, 0, 0.16);
        ctx.strokeStyle = s.line;
        ctx.lineWidth = 0.03;
        ctx.beginPath();
        ctx.arc(0, 0, 0.145, 0, TAU);
        ctx.stroke();
        ctx.rotate(spin + i * 0.49);
        ctx.fillStyle = s.mid;
        dot(ctx, 0.07, 0, 0.036);
        ctx.restore();
      }

      ctx.rotate(shaft);
      ctx.fillStyle = s.pale;
      dot(ctx, 0, 0, 0.84);
      ctx.fillStyle = s.deep;
      dot(ctx, 0, 0, 0.65);
      ctx.strokeStyle = s.line;
      ctx.lineWidth = 0.03;
      ctx.beginPath();
      ctx.arc(0, 0, 0.825, 0, TAU);
      ctx.stroke();
      ctx.fillStyle = s.card;
      ctx.fillRect(-0.09, -0.61, 0.18, 0.28);
      ctx.rotate(-shaft);

      if (hit) {
        ctx.globalAlpha = 1 - age / 58;
        ctx.strokeStyle = s.amber;
        ctx.lineWidth = 0.035;
        ctx.beginPath();
        ctx.arc(0, 1.18, 0.04 + age / 170, 0, TAU);
        ctx.stroke();
      }
      ctx.restore();
    }
    return {draw};
  }

  // Coordinates are in the surface's drawing space. The caller supplies the exact displayed value.
  function flyNumber(surface, value, from, to, progress) {
    const p = clamp(progress, 0, 1);
    const eased = p * p * (3 - 2 * p);
    const {ctx, ink, paper, label} = surface;
    const x = from.x + (to.x - from.x) * eased;
    const y = from.y + (to.y - from.y) * eased - Math.sin(Math.PI * p) * label * 0.5;
    const text = String(value);
    const width = ctx.measureText(text).width + label * 0.5;
    ctx.fillStyle = paper;
    ctx.fillRect(x - width / 2, y - label * 0.52, width, label * 1.04);
    ctx.fillStyle = ink;
    ctx.textAlign = 'center';
    ctx.fillText(text, x, y);
    ctx.textAlign = 'left';
  }

  const kit = {features, surface, recorder, window: windowBracket, bearing, bearingAngles, flyNumber, line, dot};
  if (typeof module === 'object' && module.exports) module.exports = kit;
  if (typeof window !== 'undefined') window.MotionKit = kit;
})();
