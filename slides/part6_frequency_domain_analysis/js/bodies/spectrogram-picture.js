// composition: A vertical scanner deposits two shaded bands beside a separate vertical grayscale key.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('spectrogram-picture', {
    draw(api) {
      const s = api.surface;
      const {w, h, label: u, ctx: c} = s;
      const box = {x: 0, y: 0, w, h};
      const keyX = w - 3.2 * u;
      const right = keyX - 3.2 * u;
      const x = v => 2.65 * u + v / 2 * (right - 2.65 * u);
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
      text('Frequency (Hz)', 4.55 * u, u);
      text('Schematic', w - 3.7 * u, u);
      text('Time (s)', x(1), h - 0.85 * u);
      for (const v of [0, 1, 2]) text(String(v), x(v), base + 0.85 * u);
      for (const v of [0, 5, 20, 25]) text(String(v), x(0) - 1.3 * u, y(v));
      line(x(0), y(25), x(0), base, s.steel);
      line(x(0), base, x(2), base, s.steel);
      c.setLineDash([0.3 * u, 0.18 * u]);
      line(x(1), base, x(1), y(25), s.edge);
      c.setLineDash([]);
      const keyTop = y(20);
      text('Strength', keyX, keyTop - 1.15 * u);
      const shades = [s.ink, s.steel, s.grey, s.grid, s.card];
      const height = (y(5) - keyTop) / shades.length;
      const keyWidth = 1.45 * u;
      shades.forEach((shade, i) => {
        c.fillStyle = shade;
        c.fillRect(keyX - keyWidth / 2, keyTop + i * height, keyWidth, height);
      });
      c.strokeStyle = s.steel;
      c.lineWidth = 1;
      c.strokeRect(keyX - keyWidth / 2, keyTop, keyWidth, height * shades.length);

      const first = api.stage < 2;
      const age = api.since;
      const front = first ? d.loop(age, 2) / 2 : age < 2 ? 1 + age / 2 : d.loop(age - 2, 4) / 2;
      const deposit = Math.min(first ? 1 : 2, (first ? 0 : 1) + age / 2);
      const half = Math.min(0.68 * u, (base - y(5)) * 0.37);
      for (const [start, freq, ink] of [[0, 5, s.blue], [1, 20, s.orange]]) {
        const row = y(freq);
        const end = Math.min(start + 1, deposit);
        if (end <= start) continue;
        c.fillStyle = s.ink;
        c.fillRect(x(start), row - half, x(end) - x(start), 2 * half);
        line(x(start), row - half, x(start), row + half, ink, 0.16 * u);
        line(x(end), row - half, x(end), row + half, ink, 0.16 * u);
      }
      c.setLineDash([0.32 * u, 0.18 * u]);
      line(x(front), base, x(front), y(25), s.steel, u * 0.075);
      c.setLineDash([]);
      const edge = base;
      c.fillStyle = front < 1 ? s.blue : s.orange;
      c.beginPath();
      c.arc(x(front), edge, 0.24 * u, 0, Math.PI * 2);
      c.fill();
    },
  });
})();
