// composition: A vertical scanner deposits two shaded bands around a central grayscale key.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('spectrogram-picture', {
    draw(api, t) {
      const s = api.surface;
      const {w, h, label: u, ctx: c} = s;
      const box = {x: 0, y: 0, w, h};
      const x = v => 3 * u + v / 2 * (w - 4 * u);
      const base = h - 2.5 * u;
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
      text('Time (s)', x(1), h - 0.7 * u);
      for (const v of [0, 1, 2]) text(String(v), x(v), base + 0.85 * u);
      for (const v of [0, 5, 20, 25]) text(String(v), x(0) - 1.3 * u, y(v));
      line(x(0), y(25), x(0), base, s.steel);
      line(x(0), base, x(2), base, s.steel);
      const time = d.loop(t, 4) / 2;


      c.setLineDash([0.3 * u, 0.18 * u]);
      line(x(1), base, x(1), y(25), s.edge);
      c.setLineDash([]);
      const key = y(12.5);
      text('Strength', x(1), key - 0.85 * u);
      const shades = [s.card, s.grid, s.grey, s.steel, s.ink];
      const cell = (x(2) - x(0)) / 10;
      shades.forEach((shade, i) => {
        c.fillStyle = shade;
        c.fillRect(x(1) + (i - 2.5) * cell, key, cell, u * 0.65);
      });
      c.strokeStyle = s.steel;
      c.lineWidth = 1;
      c.strokeRect(x(1) - 2.5 * cell, key, 5 * cell, u * 0.65);
      const front = api.stage === 1 ? time % 1 : time;
      const half = Math.min(0.55 * u, (base - y(5)) * 0.35);
      for (const [start, freq, ink] of [[0, 5, s.blue], [1, 20, s.orange]]) {
        const row = y(freq);
        const end = Math.min(start + 1, front);
        if (api.stage === 2 && start === 0) {
          c.fillStyle = s.ink;
          c.fillRect(x(0), row - half, x(1) - x(0), 2 * half);
          line(x(0), row - half, x(0), row + half, ink, 0.22 * u);
          line(x(1), row - half, x(1), row + half, ink, 0.22 * u);
          continue;
        }
        if (end <= start) continue;
        c.fillStyle = s.ink;
        c.globalAlpha = 0.22;
        c.fillRect(x(start), row - half, x(start + 1) - x(start), 2 * half);
        c.globalAlpha = 1;
        c.fillRect(x(start), row - half, x(end) - x(start), 2 * half);
        line(x(start), row - half, x(start), row + half, ink, 0.22 * u);
        line(x(end), row - half, x(end), row + half, ink, 0.22 * u);
      }
      const row = y(front < 1 ? 5 : 20);
      const edge = front < 1 ? base : y(25);
      line(x(front), edge, x(front), row, s.steel, u * 0.08);
      c.fillStyle = front < 1 ? s.blue : s.orange;
      c.beginPath();
      c.arc(x(front), edge, 0.24 * u, 0, Math.PI * 2);
      c.fill();
    },
  });
})();
