// composition: A tightening wave projects its moving frequency onto a spread of lines.
(() => {
  'use strict';
  const d = DspKit;
  const fs = 200;
  const rate = t => 5 + 7.5 * t;
  const wave = t => Math.cos(2 * Math.PI * t * (5 + 3.75 * t));
  const spectrum = d.amplitude(d.sample(wave, fs, 2), fs);

  Scene.register('rising-rate', {
    draw(api, t) {
      const s = api.surface;
      const {w, h, label: u, ctx: c} = s;
      const box = {x: 0, y: 0, w, h};
      const x = p => 3 * u + p * (w - 4 * u);
      const text = (value, px, py) => d.label(s, box, value, px, py);
      const line = (a, b, end, bottom, color, width = 1) => {
        c.strokeStyle = color;
        c.lineWidth = width;
        c.beginPath();
        c.moveTo(a, b);
        c.lineTo(end, bottom);
        c.stroke();
      };
      d.card(s, {x: 2, y: 2, w: w - 4, h: h - 4});
      const time = d.loop(t, 4) / 2;
      const mid = h * 0.25;
      const scale = mid - 1.65 * u;
      const base = h - 2.4 * u;
      const height = base - h / 2 - 1.6 * u;
      text('Reading (units)', x(0.22), u);
      text('Slowed playback', x(0.77), u);
      line(x(0), mid, x(1), mid, s.steel);
      line(x(0), mid - scale, x(0), mid + scale, s.steel);
      for (const v of [-1, 0, 1]) text(String(v), x(0) - 1.3 * u, mid - v * scale);
      for (const v of [0, 2]) text(String(v), x(v / 2), h / 2 - 0.85 * u);
      text('Time (s)', x(0.5), h / 2 - 0.85 * u);
      c.setLineDash([0.25 * u, 0.15 * u]);
      line(x(time / 2), mid - scale, x(time / 2), mid + scale, s.steel);
      c.setLineDash([]);
      for (const end of [2, time]) {
        c.beginPath();
        for (let i = 0; i <= end * fs; i++) c.lineTo(x(i / 400), mid - wave(i / fs) * scale);
        c.strokeStyle = end === 2 ? s.edge : s.blue;
        c.lineWidth = u * 0.11;
        c.stroke();
      }
      c.fillStyle = s.orange;
      c.beginPath();
      c.arc(x(time / 2), mid - wave(time) * scale, 0.26 * u, 0, 2 * Math.PI);
      c.fill();
      if (api.stage < 2) return;
      text('Amplitude (units)', x(0.5), h / 2 + 0.52 * u);
      line(x(0), base, x(1), base, s.steel);
      line(x(0), base, x(0), base - height, s.steel);
      for (const v of [0, 0.4]) text(String(v), x(0) - 1.4 * u, base - v * height / 0.4);
      for (const v of [0, 5, 10, 15, 20, 25]) text(String(v), x(v / 25), base + 0.8 * u);
      text('Frequency (Hz)', x(0.5), h - 0.65 * u);
      const growth = d.ramp(api.since, 0, 1);
      for (let i = 0; spectrum.freqs[i] <= 25; i++) {
        const px = x(spectrum.freqs[i] / 25);
        line(px, base, px, base - spectrum.values[i] * growth * height / 0.4, s.blue, 0.11 * u);
      }
      const top = base - height;
      line(x(0.2), top, x(0.8), top, s.deep, 0.08 * u);
      for (const p of [0.2, 0.8]) line(x(p), top, x(p), top + 0.3 * u, s.deep, 0.08 * u);
      const point = x(rate(time) / 25);
      line(point, top - 0.25 * u, point, top + 0.25 * u, s.orange, 0.2 * u);
    },
  });
})();
