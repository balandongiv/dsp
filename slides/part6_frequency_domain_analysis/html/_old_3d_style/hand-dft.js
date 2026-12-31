(() => {
  'use strict';
  const d = DspKit;
  const samples = d.Records.B.samples.find(a => a.join() === '1,0,-1,0');
  const test = (k, i) => Math.cos(2 * Math.PI * k * i / samples.length);
  const products = k => Array.from(samples, (a, i) => a * Math.round(test(k, i)));
  const sum = k => products(k).reduce((a, b) => a + b, 0);

  Scene.register('hand-dft', {
    draw(api, t) {
      const s = api.surface;
      const {ctx: c, w, h, label: l} = s;
      const box = {x: 0, y: 0, w, h};
      const k = api.stage - 2;
      const age = d.loop(api.since, 6);
      const left = Math.max(w * .3, l * 5.6);
      const span = w - left - .5 * l;
      const x = i => left + (i + .25) * span / 4;
      const bin = j => left + (j + .5) * span / 3;
      const row = h * .235;
      const amp = Math.min(row * .27, (row - 1.2 * l) / 2);
      const base = h - 1.65 * l;
      function line(x1, y1, x2, y2, color, width = .1) {
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x2, y2);
        c.strokeStyle = s[color];
        c.lineWidth = l * width;
        c.stroke();
      }
      function dot(x, y, color, r = .17) {
        c.beginPath();
        c.arc(x, y, l * r, 0, Math.PI * 2);
        c.fillStyle = s[color];
        c.fill();
      }
      function number(v, px, py, color) {
        d.label(s, box, String(v).replace('-', '−'), px + .28 * l, py, {color, align: 'left'});
      }
      const focus = d.loop(t, 4) / 4 * 4;
      const merge = d.ramp(age, 2.1, .85);
      const stack = d.ramp(age, 2.95, .55);
      const land = d.ramp(age, 3.5, .65);
      for (let r = 0; r < (k < 0 ? 1 : 3); r++) {
        const y = row * (r + .5);
        const color = ['ink', 'blue', 'purple'][r];
        const values = [samples, Array.from(samples, (_, i) => Math.round(test(k, i))), products(k)][r];
        d.label(s, box, ['Samples', 'Test wave', 'Multiply'][r], .55 * l, y, {align: 'left', color});
        line(left, y, left + span, y, 'grid');
        if (!r) {
          const scan = left + span * focus / 4;
          c.fillStyle = s.grid;
          c.globalAlpha = .35;
          c.fillRect(scan - .16 * l, y - row * .44, .32 * l, row * .88);
          c.globalAlpha = 1;
        }
        if (r === 1) {
          c.beginPath();
          for (let j = 0; j <= 120; j++) {
            const i = 3 * j / 120 * d.ramp(age, 0, .6);
            c.lineTo(x(i), y - amp * test(k, i));
          }
          c.strokeStyle = s.blue;
          c.lineWidth = .12 * l;
          c.stroke();
        }
        values.forEach((v, i) => {
          const start = [k < 0 ? i * .38 : -1, i * .17, .65 + i * .34][r];
          const p = d.ramp(age, start, .25);
          if (!p) return;
          const bar = r === 2;
          const px = x(i) + (bar ? merge * (bin(k) - x(i)) : 0);
          const pile = bar && sum(k) && i === 2 ? stack : 0;
          const py = y - amp * pile;
          const height = amp * v * p * (bar && !sum(k) ? 1 - stack : 1);
          c.save();
          c.globalAlpha = bar ? (1 - land) * (v ? 1 : 1 - merge) : p;
          line(px, py, px, py - height, color, bar ? .43 : .13);
          dot(px, py - height, color, !r && Math.floor(focus) === i ? .24 : .15);
          if (!bar || !merge) {
            c.globalAlpha *= bar ? 1 - d.ramp(age, 1.96, .14) : 1;
            number(v, px, py - height, color);
          }
          c.restore();
        });
      }
      if (k < 0) return;
      d.label(s, box, 'Add', .55 * l, base - .45 * l, {align: 'left', color: 'teal'});
      line(left, base, left + span, base, 'steel');
      for (let j = 0; j <= 2; j++) {
        const px = bin(j);
        d.label(s, box, String(j), px, base + .75 * l);
        if (j > k || (j === k && !land)) continue;
        const p = j === k ? land : 1;
        const y = row * 2.5 + (base - row * 2.5) * p;
        const top = y - sum(j) * amp * p;
        line(px, y, px, top, 'teal', .24);
        dot(px, top, 'teal');
        number(sum(j), px, top, 'teal');
      }
    }
  });
})();

