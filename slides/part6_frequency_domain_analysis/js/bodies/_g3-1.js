// composition: Shared frequency scales and moving measurement guides.
window.SpectrumDrawing = (s, t, since) => {
  const {ctx: c, w, h, label: L} = s;
  const d = DspKit;
  const ramp = (start = 0, duration = 1) => d.ramp(since, start, duration);
  const mix = (a, b, p) => a + (b - a) * p;
  const line = (x, y, u, v, color = s.line, width = .075, dash = []) => {
    c.save();
    c.strokeStyle = color;
    c.lineWidth = L * width;
    c.setLineDash(dash);
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(u, v);
    c.stroke();
    c.restore();
  };
  const dot = (x, y, color, radius = .21) => {
    c.fillStyle = color;
    c.beginPath();
    c.arc(x, y, L * radius, 0, 2 * Math.PI);
    c.fill();
  };
  const tag = (text, x, y, color = s.ink) => d.plate(s, String(text), x, y, {color});
  const span = (x, u, y, color = s.mid) => {
    line(x, y, u, y, color);
    for (const a of [x, u]) line(a, y - L * .2, a, y + L * .2, color);
  };
  const A = d.Records.A;
  const peaks = A.parts.map((fn, i) => {
    const values = d.amplitude(d.sample(fn, A.fs, A.seconds), A.fs).values;
    const a = Math.max(...values);
    return {f: values.indexOf(a) / A.seconds, a: +a.toFixed(6), color: i ? s.orange : s.blue, fn};
  });
  const plot = (title, max, top, bottom, end = 10, ticks = [0, 3, 5, 8, 10]) => {
    const x = f => 3.7 * L + (w - 5.3 * L) * f / end;
    const y = a => bottom - (bottom - top) * a / max;
    tag(title, w / 2, top - 1.45 * L);
    for (const a of [0, max / 2, max]) {
      line(x(0), y(a), x(end), y(a), a ? s.grid : s.ink);
      tag(+a.toFixed(6), 1.85 * L, y(a));
    }
    line(x(0), top, x(0), bottom, s.ink);
    for (const f of ticks) {
      line(x(f), bottom, x(f), bottom + .25 * L);
      tag(f, x(f), bottom + L);
    }
    tag('Frequency (Hz)', w / 2, bottom + 2.45 * L);
    return {x, y};
  };
  const wave = (fn, y, height, color, duration, p) => {
    const x = u => L + (w - 2 * L) * u;
    line(x(0), y, x(1), y, s.grid);
    for (const limit of [1, p]) {
      c.save();
      c.globalAlpha = limit === 1 ? .25 : 1;
      c.lineWidth = L * .12;
      c.strokeStyle = color;
      c.beginPath();
      const count = Math.ceil(240 * limit);
      for (let i = 0; i <= count; i++) {
        const u = Math.min(limit, i / 240);
        c.lineTo(x(u), y - height * fn(duration * u));
      }
      c.stroke();
      c.restore();
    }
    dot(x(p), y - height * fn(duration * p), color);
  };
  return {line, dot, tag, span, plot, wave, peaks, ramp, mix};
};
