// composition: Shared plotting primitives for aligned time sweeps and signed measurements.
var G12 = (() => {
  const d = DspKit;
  function plot(s, x, y, w, h, scale, fn, color, p, complete) {
    const chart = {
      plot: {x: 0, y: 0, w: s.w, h: s.h},
      X: t => x + w * t,
      Y: a => y - h * a / scale,
    };
    const line = (a, b, u, v, color = s.grid, dash, width = 1) =>
      d.curve(s, chart, [{x: a, y: b}, {x: u, y: v}], {color, dash, width});
    const dot = (t, a, color, radius = 0.23) => {
      const c = s.ctx;
      c.beginPath();
      c.arc(chart.X(t), chart.Y(a), radius * s.label, 0, 2 * Math.PI);
      c.fillStyle = color;
      c.fill();
    };
    line(0, 0, 1, 0, s.steel);
    line(0, -scale, 0, scale, s.steel);
    const points = Array.from({length: 241}, (_, i) => ({x: i / 240, y: fn(i / 240)}));
    if (complete) d.curve(s, chart, points, {color: s.edge, width: s.label * 0.1});
    const active = points.slice(0, Math.floor(240 * p) + 1);
    active.push({x: p, y: fn(p)});
    d.curve(s, chart, active, {color, width: s.label * 0.13});
    dot(p, fn(p), color, 0.31);
    return {line, dot, X: chart.X, Y: chart.Y};
  }
  function frame(s, title = true) {
    const {w, h, label: l} = s;
    const box = {x: 0, y: 0, w, h};
    d.card(s, {x: 0.5*l, y: 0.5*l, w: w-l, h: h-l});
    const label = (text, x, y, color) => d.label(s, box, text, x, y, {color});
    const x = 2.6*l;
    const width = w - 4.2*l;
    if (title) {
      for (const t of [0, 0.5, 1]) label(String(t), x+width*t, h-3.1*l);
      label('Time (s)', w*0.3, h-1.55*l);
      label('Slowed playback', w*0.72, h-1.55*l);
    }
    return {x, width, label, l, h, w};
  }
  return {plot, frame};
})();
