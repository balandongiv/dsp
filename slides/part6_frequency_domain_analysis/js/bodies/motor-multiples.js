// composition: Three synchronized sweeps count completed cycles against a stepped frequency scale.
(() => {
  'use strict';

  const d = DspKit;
  const k = d.Records.K;
  const base = k.rpm / 60;
  const spectrum = d.amplitude(k.samples, k.fs);
  const sizes = [1, 2, 3].map(n => spectrum.values[Math.round(n * base * k.seconds)]);

  Scene.register('motor-multiples', {
    draw(api, t) {
      const s = api.surface;
      if (!s) return;
      const c = s.ctx;
      const l = s.label;
      const {w, h} = s;
      const stacked = w < 700;
      const split = stacked ? h * 0.55 : w * 0.56;
      const header = stacked ? 0 : 1.3 * l;
      const wave = {x: 0, y: header, w: stacked ? w : split, h: stacked ? split : h - header};
      const freq = {x: stacked ? 0 : split, y: stacked ? split : header, w: w - (stacked ? 0 : split),
        h: h - (stacked ? split : header)};
      const colors = [s.blue, s.orange, s.purple];
      const count = api.stage < 2 ? 1 : 3;
      const age = d.loop(api.since, 5.3);
      const p = Math.min(1, age / 4);
      const left = 2.1 * l;
      const right = wave.w - 1.1 * l;
      const row = (wave.h - (stacked ? 3.2 : 1.9) * l) / 3;
      const top = (stacked ? 1.9 : 1.6) * l;
      const span = right - left;
      const x = freq.x + 2.6 * l;
      const y = freq.y + freq.h - 3.35 * l;
      const height = y - freq.y - 2.6 * l;
      const step = (w - x - 1.5 * l) * base / 80;

      function line(x1, y1, x2, y2, color, width) {
        c.strokeStyle = color;
        c.lineWidth = width;
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x2, y2);
        c.stroke();
      }

      c.save();
      c.lineCap = 'round';
      d.card(s, wave);
      d.card(s, freq);
      d.label(s, {x: 0, y: 0, w, h}, 'Slowed playback', w / 2, stacked ? l : 0.65 * l);
      d.label(s, wave, '0', left, wave.y + wave.h - 0.9 * l);
      d.label(s, wave, (1 / base) + ' s', right - 0.4 * l, wave.y + wave.h - 0.9 * l);
      d.label(s, freq, 'Size (units)', freq.x + freq.w / 2, freq.y + 0.86 * l);
      d.label(s, freq, 'Frequency (Hz)', freq.x + freq.w / 2, h - l);
      line(x, y, w - 1.5 * l, y, s.ink, 1);
      line(x, y, x, y - height, s.ink, 1);
      d.label(s, freq, '1', x - l, y - height);
      d.label(s, freq, '0', x - l, y);
      for (let n = 1; n <= 3; n++) {
        const tick = x + step * n;
        d.label(s, freq, String(n * base), tick, y + 0.86 * l);
        line(tick, y, tick, y - height, s.grid, 1);
      }
      c.setLineDash([4, 4]);
      line(left + p * span, top, left + p * span, top + 3 * row, s.steel, 1);
      c.setLineDash([]);
      for (let n = 1; n <= count; n++) {
        const center = top + (n - 0.5) * row;
        const color = colors[n - 1];
        const amplitude = row * 0.37 * sizes[n - 1];
        const closed = Math.floor(n * p);
        const level = center - amplitude;
        line(left, center, right, center, s.steel, 1);
        d.label(s, wave, String(closed), l, center, {color: ['blue', 'orange', 'purple'][n - 1]});
        for (const limit of [1, p]) {
          c.globalAlpha = limit === 1 ? 0.24 : 1;
          c.beginPath();
          for (let i = 0; i <= 180; i++) {
            const u = Math.min(limit, i / 180);
            c.lineTo(left + span * u, center - amplitude * Math.cos(2 * Math.PI * n * u));
            if (u === limit) break;
          }
          c.strokeStyle = color;
          c.lineWidth = 0.14 * l;
          c.stroke();
        }
        c.globalAlpha = 1;
        for (let i = 1; i <= closed; i++) {
          const mark = left + span * i / n;
          line(mark, level - 0.12 * l, mark, level + 0.24 * l, color, 0.22 * l);
        }
        const rise = n === 1 && count === 3 ? 1 : d.ramp(api.since, 4.38, 0.6);
        const tick = x + n * step;
        if (rise > 0) {
          line(tick, y, tick, y - height * sizes[n - 1] * rise, color, 0.25 * l);
        }
        if (closed && age < 4.55) {
          const hop = d.ramp(age, 4 * closed / n, 0.38);
          const position = x + (closed - 1 + hop) * step;
          const lift = Math.sin(Math.PI * hop);
          c.fillStyle = color;
          c.beginPath();
          c.arc(position, y - l * (0.18 + 0.55 * lift + (3 - n) * 0.35), 0.15 * l, 0, 2 * Math.PI);
          c.fill();
        }
      }
      c.restore();
    },
  });
})();

