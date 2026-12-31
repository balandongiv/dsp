// composition: Shared geometry for aligned sample strips and frequency plots.
globalThis.G5 = (() => {
  const d = DspKit;

  function line(s, points, color, width = 0.1, dash = []) {
    const c = s.ctx;
    c.save();
    c.strokeStyle = color;
    c.lineWidth = s.label * width;
    c.lineJoin = c.lineCap = 'round';
    c.setLineDash(dash);
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
    c.stroke();
    c.restore();
  }

  function dot(s, x, y, color, radius = 0.19, hollow = false) {
    const c = s.ctx;
    c.beginPath();
    c.arc(x, y, s.label * radius, 0, Math.PI * 2);
    c.fillStyle = hollow ? s.card : color;
    c.fill();
    if (hollow) {
      c.strokeStyle = color;
      c.lineWidth = s.label * 0.08;
      c.stroke();
    }
  }

  function text(s, value, x, y, color = s.ink) {
    d.label(s, {x: 0, y: 0, w: s.w, h: s.h}, String(value), x, y, {color});
  }

  function frame(s) {
    const u = s.label;
    d.card(s, {x: u * 0.2, y: u * 0.2, w: s.w - u * 0.4, h: s.h - u * 0.4});
    return p => u + (s.w - 2 * u) * p;
  }

  function plot(s, values, X, Y, p, color, dash = [], samples = false) {
    const n = values.length - 1;
    const points = values.map((v, i) => [X(i / n), Y(v)]);
    line(s, points, s.edge, 0.08, dash);
    const index = Math.floor(n * p);
    const active = points.slice(0, index + 1);
    if (index < n) {
      const fraction = n * p - index;
      active.push([X(p), Y(values[index] * (1 - fraction) + values[index + 1] * fraction)]);
    }
    line(s, active, color, 0.12, dash);
    if (samples) {
      for (let i = 0; i <= index; i++) dot(s, ...points[i], color, 0.09);
    }
    dot(s, ...active.at(-1), color, 0.22, dash.length > 0);
  }

  function taper(name, hann) {
    const n = d.Records.E.fs;
    const values = Array.from(d.weights(name, n));
    const reference = Array.from(d.weights('hann', n));
    const cosine = Array.from(d.sample(d.tone(1), n, 1));
    const scale = (values[n / 2] - values[0]) / 2;
    const offset = values[0] + scale;

    return function draw({surface: s, stage, since}) {
      const X = frame(s);
      const u = s.label;
      const h = s.h;
      const p = d.loop(since, hann ? 3 : 2) / (hann ? 3 : 2);
      const pos = k => X(k * (n - 1) / n);
      const base = h - 3.3 * u;
      const top = hann ? h * 0.55 : 3.3 * u;
      const Y = v => base - v * (base - top);
      const middle = (1.8 * u + top - 1.4 * u) / 2;
      const C = v => middle - v * (middle - 1.8 * u);
      const start = d.ramp(since, 0, 0.8);
      const progress = stage === 2 ? p * d.ramp(since, 1, 0.6) : p;
      text(s, 'Weight', X(0.5), u, s.blue);
      text(s, 'Record position', X(0.5), h - u);
      for (const f of [0, 0.5, 1]) {
        text(s, 360 * f + '°', X(f), h - 2.4 * u);
        line(s, [[X(f), top], [X(f), base]], s.grid, 0.05, d.DASH);
      }
      line(s, [[X(0), base], [X(1), base]], s.grey, 0.06);
      if (hann) {
        line(s, [[X(0), middle], [X(1), middle]], s.grid, 0.06);
        plot(s, cosine, pos, C, progress, s.teal, [], true);
        line(s, [[pos(progress), C(1)], [pos(progress), base]], s.steel, 0.05, d.DASH);
      } else {
        plot(s, reference, pos, Y, p, s.grey, d.DASH);
        dot(s, X(0.5), Y(1), s.blue, 0.18, true);
      }
      if (stage === 1) {
        if (!hann) dot(s, X(0), Y(values[0] * start), s.orange);
        return;
      }
      const formula = offset.toFixed(2) + ' − ' + scale.toFixed(2) + ' × 1';
      const fy = hann ? top - 0.6 * u : 2.25 * u;
      const target = X(0.5) + s.ctx.measureText(formula).width / 2 - u * 0.3;
      const expression = start < 1 ? formula.slice(0, -1) : formula;
      const center = start < 1 ? X(0.5) - u * 0.3 : X(0.5);
      if (start >= 1 || since > 0.6) text(s, expression, center, fy);
      const landing = d.ramp(since, 0.8, 0.7);
      if (landing < 1) {
        const source = hann ? C(1) : Y(values[0]);
        const x = X(0) + (target - X(0)) * start * (1 - landing);
        const y = source + (fy - source) * start;
        if (start < 1) d.plate(s, '1', x, y, {color: 'orange'});
        else dot(s, x, y + (Y(values[0]) - y) * landing, s.orange);
      }
      if (since >= 1.5) {
        plot(s, values, pos, Y, progress, s.blue, [], hann);
        d.plate(s, String(+values[0].toFixed(2)), X(0.08), Y(values[0]) - u, {color: 'orange'});
      }
    };
  }
  function responses(limit, resolution) {
    const G = d.Records.G;
    const offsets = Array.from({length: limit * resolution + 1}, (_, i) => i / resolution);
    return G.windows.map(name => {
      const values = d.dense(G.weights(name), G.n, offsets);
      const amplitudes = Array.from(values, (v, i) => v / values[0] / (i ? 2 : 1));
      const zero = amplitudes.findIndex(v => v < 1e-7);
      const peak = amplitudes.indexOf(Math.max(...amplitudes.slice(zero)));
      return {name, amplitudes, zero, peak};
    });
  }
  return {line, dot, text, frame, plot, taper, responses};
})();




