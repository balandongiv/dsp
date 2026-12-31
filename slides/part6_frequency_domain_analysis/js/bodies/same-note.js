// composition: Two players feed aligned waveforms above paired, differently marked harmonic stems.
(() => {
  'use strict';

  const d = DspKit;
  const note = d.Records.N;
  const instruments = ['flute', 'violin'];
  const signals = instruments.map(name => note.fn(name));
  const peak = Math.max(...signals.flatMap(fn => Array.from({length: 200}, (_, i) => Math.abs(fn(i / 200 / note.fundamental)))));

  function player(s, x, y, scale, violin, phase, playing) {
    const c = s.ctx;
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    c.lineJoin = 'round';
    c.lineCap = 'round';
    c.lineWidth = 1.5;

    function shape(fill, ...coords) {
      c.beginPath();
      for (let i = 0; i < coords.length; i += 2) c.lineTo(coords[i], coords[i + 1]);
      if (fill) {
        c.closePath();
        c.fillStyle = fill;
        c.fill();
      }
      c.strokeStyle = s.line;
      c.stroke();
    }

    function oval(x, y, rx, ry, fill) {
      c.beginPath();
      c.ellipse(x, y, rx, ry, 0, 0, 2 * Math.PI);
      c.fillStyle = fill;
      c.fill();
      c.strokeStyle = s.line;
      c.stroke();
    }

    const breath = violin ? 0 : 1.5 * Math.sin(phase);
    const shirt = playing ? s.mid : s.pale;
    shape(shirt, 9, 96, 12, 59, 26, 45 - breath, 44, 45 - breath, 57, 59, 64, 96);
    shape(s.card, 27, 34, 41, 36, 41, 47, 34, 55, 26, 46);
    oval(34, 25, 17, 20, s.card);
    shape(s.deep, 16, 30, 13, 17, 20, 7, 34, 3, 48, 7, 53, 17, 38, 13, 28, 21, 24, 34);
    oval(24, 27, 4, 5, s.pale);
    oval(42, 24, 1.5, 1.5, s.ink);
    shape(s.card, 48, 23, 54, 30, 49, 31);
    shape(null, 42, 36, 50, 36);
    shape(null, 34, 57, 37, 94);
    if (!violin) {
      shape(s.pale, 49, 35, 149, 35, 149, 41, 49, 41);
      shape(null, 55, 35, 55, 41);
      for (let i = 0; i < 8; i++) oval(69 + 9 * i, 38, 2.4, 2.4, s.card);
      for (const hand of [79, 114]) {
        const elbow = hand === 79 ? 42 : 94;
        const shoulder = hand === 79 ? 18 : 50;
        shape(shirt, shoulder, 54, elbow, 75, hand - 6, 44, hand + 4, 50, elbow, 89, shoulder, 69);
        oval(hand, 44, 8, 7, s.card);
        for (let i = -1; i <= 1; i++) oval(hand + i * 5, 37, 2.5, 5, s.card);
      }
    } else {
      const stroke = playing ? 17 * Math.sin(phase) : 0;
      shape(shirt, 49, 54, 83, 82, 119, 57, 126, 64, 84, 95, 49, 72);
      shape(s.pale, 35, 53, 40, 43, 53, 39, 64, 45, 77, 41, 89, 45, 94, 55, 87, 67,
        75, 69, 64, 64, 52, 70, 39, 65);
      shape(s.deep, 40, 49, 53, 48, 53, 58, 41, 58);
      shape(s.deep, 75, 50, 137, 50, 137, 57, 75, 57);
      oval(142, 54, 7, 8, s.pale);
      for (const offset of [-1, 1]) {
        oval(135, 54 + offset * 8, 3, 3, s.deep);
        shape(null, 59, 54 + offset * 9, 62, 53 + offset * 9, 60, 55 + offset * 9, 64, 55 + offset * 9);
      }
      shape(s.card, 70, 47, 74, 47, 74, 60, 70, 60);
      c.lineWidth = 0.8;
      for (let i = 0; i < 4; i++) shape(null, 51, 51 + i * 1.6, 138, 51 + i * 1.6);
      c.lineWidth = 1.5;
      oval(120, 60, 8, 7, s.card);
      for (let i = 0; i < 3; i++) oval(113 + i * 5, 51, 2.5, 5, s.card);
      const grip = 81 + stroke;
      shape(shirt, 18, 54, 34, 76, 76, grip - 6, 79, grip + 5, 32, 91, 13, 67);
      shape(s.card, 80, -12 + stroke, 86, -12 + stroke, 86, grip, 80, grip);
      shape(s.deep, 79, grip - 7, 87, grip - 7, 87, grip + 6, 79, grip + 6);
      oval(81, grip, 7, 6, s.card);
    }
    c.restore();
  }

  Scene.register('same-note', {
    draw(api, t) {
      const s = api.surface;
      if (!s) return;
      const {w, h, label: l, ctx: c} = s;
      const box = {x: 0, y: 0, w, h};
      const joined = api.stage >= 2;
      const colors = [s.blue, s.purple];
      const top = 1.6 * l;
      const row = (h - 6.75 * l) / 2;
      const scale = Math.min(row / 142, w / 460);
      const left = 149 * scale + 0.5 * l;
      const right = w - l;
      const span = right - left;
      const phase = d.loop(t, 4) / 4;
      const progress = Math.min(1, phase * 1.25);
      const base = h - 2.95 * l;
      const height = base - top - 2 * row - 0.4 * l;
      const axis = 7.1 * l;
      const spacing = (w - axis - l) / 4;
      const delta = Math.min(0.45 * l, spacing / 8);
      c.save();
      c.lineCap = 'round';
      d.card(s, box);
      d.label(s, box, 'Synthetic example', w / 2, 0.85 * l);

      function line(x1, y1, x2, y2, color, width) {
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x2, y2);
        c.strokeStyle = color;
        c.lineWidth = width;
        c.stroke();
      }

      if (joined) {
        c.setLineDash([4, 4]);
        for (let i = 0; i <= 2; i++) {
          const x = left + span * i / 2;
          line(x, top, x, top + 2 * row, s.steel, 1);
        }
        c.setLineDash([]);
      }
      for (let i = 0; i < 2; i++) {
        const active = !i || joined;
        const center = top + (i + 0.5) * row;
        const color = colors[i];
        const origin = center - (i ? 54 : 38) * scale;
        c.save();
        if (!active) c.globalAlpha = 0.42;
        player(s, 0.5 * l, origin, scale, i, 2 * Math.PI * phase, active);
        c.restore();
        d.label(s, box, i ? 'Violin' : 'Flute', right, center - 0.8 * l,
          {align: 'right', color: active ? color : s.grey});
        line(left, center, right, center, s.steel, 1);
        c.fillStyle = color;
        if (active && i) c.fillRect(right - 3.75 * l, center - 0.93 * l, 0.25 * l, 0.25 * l);
        if (active && !i) {
          c.beginPath();
          c.arc(right - 3.1 * l, center - 0.8 * l, 0.14 * l, 0, 2 * Math.PI);
          c.fillStyle = color;
          c.fill();
        }
        if (!active) continue;
        const amplitude = (row / 2 - 0.2 * l) / peak;
        const wave = u => center - amplitude * signals[i](2 * u / note.fundamental);
        line(left, center, left, wave(0), color, 0.12 * l);
        for (const limit of [1, progress]) {
          c.globalAlpha = limit === 1 ? 0.26 : 1;
          c.beginPath();
          for (let j = 0; j <= 240; j++) {
            const u = Math.min(limit, j / 240);
            c.lineTo(left + span * u, wave(u));
            if (u === limit) break;
          }
          c.lineWidth = 0.14 * l;
          c.strokeStyle = color;
          c.stroke();
        }
        c.globalAlpha = 1;
        for (let j = 0; j <= 2 * progress; j++) {
          const x = left + span * j / 2;
          line(x, wave(0) - 0.13 * l, x, wave(0) + 0.13 * l, color, 0.22 * l);
        }
      }

      line(axis, base, w - l, base, s.ink, 1);
      line(axis, base, axis, base - height, s.ink, 1);
      d.label(s, box, 'Size (units)', l, base - height / 2, {align: 'left'});
      d.label(s, box, 'Frequency (Hz)', w / 2, h - 0.8 * l);
      for (let j = 0; j < 4; j++) {
        const tick = axis + (j + 0.5) * spacing;
        d.label(s, box, String(note.fundamental * (j + 1)), tick, base + 0.85 * l);
        for (let i = 0; i < 2; i++) {
          if (i && (!joined || (j && api.stage < 3))) continue;
          const x = tick + (i ? delta : -delta);
          const reveal = i ? (j ? 3 : 2) : 1;
          const growth = api.stage > reveal ? 1 : d.ramp(api.since, j * 0.16, 0.85);
          const y = base - height * note.sizes[instruments[i]][j] * growth;
          line(x, base, x, y, colors[i], 0.13 * l);
          c.fillStyle = colors[i];
          if (i) {
            c.fillRect(x - 0.15 * l, y - 0.15 * l, 0.3 * l, 0.3 * l);
          } else {
            c.beginPath();
            c.arc(x, y, 0.16 * l, 0, 2 * Math.PI);
            c.fill();
          }
        }
      }
      c.restore();
    },
  });
})();



