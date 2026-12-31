// composition: A rising time guide lays two wave ribbons on their frequency rows.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('time-frequency-idea', {
    draw(api) {
      const s = api.surface;
      const {w, h, label: u, ctx: c} = s;
      const box = {x: 0, y: 0, w, h};
      const x = v => 2.65 * u + v / 2 * (w - 3.85 * u);
      const base = h - 2.9 * u;
      const y = v => base - v / 25 * (base - 2.25 * u);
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
      text('Frequency (Hz)', w * 0.27, u);
      text('Schematic', w * 0.79, u);
      text('Time (s)', x(1), h - 0.85 * u);
      for (const v of [0, 1, 2]) text(String(v), x(v), base + 0.85 * u);
      for (const v of [0, 5, 20, 25]) text(String(v), x(0) - 1.3 * u, y(v));
      line(x(0), y(25), x(0), base, s.steel);
      line(x(0), base, x(2), base, s.steel);
      const time = d.loop(api.since, 4) / 2;
      const deposit = Math.min(2, api.since / 2);
      const rate = time < 1 ? 5 : 20;
      const color = time < 1 ? s.blue : s.orange;
      c.setLineDash([0.3 * u, 0.18 * u]);
      line(x(1), base, x(1), y(25), s.edge);
      c.setLineDash([]);
      text('Component present', x(1), y(12.5));
      for (const [start, freq, ink] of [[0, 5, s.blue], [1, 20, s.orange]]) {
        const row = y(freq);
        c.setLineDash([0.25 * u, 0.2 * u]);
        line(x(0), row, x(2), row, s.edge);
        c.setLineDash([]);
        if (api.stage < 2) continue;
        const end = Math.min(start + 1, deposit);
        if (end <= start) continue;
        const half = Math.min(0.7 * u, (base - y(5)) * 0.37);
        c.fillStyle = s.pale;
        c.fillRect(x(start), row - half, x(end) - x(start), 2 * half);
        c.strokeStyle = ink;
        c.lineWidth = 0.07 * u;
        c.strokeRect(x(start), row - half, x(end) - x(start), 2 * half);
        const {samples, fs} = d.Records.L;
        c.strokeStyle = ink;
        c.lineWidth = 0.1 * u;
        c.beginPath();
        for (let i = start * fs; i < (start + 1) * fs && i <= end * fs; i++) {
          c.lineTo(x(i / fs), row - samples[i] * half * 0.68);
        }
        c.stroke();
      }
      const tip = y(rate);
      c.setLineDash([0.25 * u, 0.15 * u]);
      line(x(time), base, x(time), tip, s.steel, u * 0.07);
      c.setLineDash([]);
      for (const py of [base, tip]) {
        c.fillStyle = color;
        c.beginPath();
        c.arc(x(time), py, u * 0.27, 0, 2 * Math.PI);
        c.fill();
      }
    },
  });
})();
