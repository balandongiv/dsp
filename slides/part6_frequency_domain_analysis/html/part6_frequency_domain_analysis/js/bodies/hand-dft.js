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
      const age = api.since * 1.7;
      d.card(s, {x: .15 * l, y: .15 * l, w: w - .3 * l, h: h - .3 * l});
      const left = Math.max(w * .3, l * 5.9);
      const span = w - left - .5 * l;
      const x = i => left + (i + .25) * span / 4;
      const bin = j => left + (j + .5) * span / 3;
      const row = h * .235;
      const amp = Math.min(row * .21, (row - 1.65 * l) / 2);
      const base = h - 1.85 * l;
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
        const labelY = py - (v === 0 ? .65 * l : 0);
        const text = String(v).replace('-', '−');
        c.fillStyle = s.card;
        c.fillRect(px + .25 * l, labelY - .49 * l, (v < 0 ? 1.3 : .7) * l, .98 * l);
        d.label(s, box, text, px + .3 * l, labelY, {color, align: 'left'});
      }
      const focus = d.loop(t, 4) / 4 * 4;
      const merge = d.ramp(age, 2.1, .85);
      const stack = d.ramp(age, 2.95, .55);
      const land = d.ramp(age, 3.5, .65);
      for (let r = 0; r < (k < 0 ? 1 : 3); r++) {
        const y = row * (r + .5);
        const color = ['ink', 'blue', 'purple'][r];
        const values = [samples, Array.from(samples, (_, i) => Math.round(test(k, i))), products(k)][r];
        d.plate(s, ['Samples', 'Test wave', 'Multiply'][r], left / 2, y, {color});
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
          const px = x(i);
          const tip = y - amp * v * p;
          c.save();
          c.globalAlpha = p;
          line(px, y, px, tip, color, bar ? .35 : .13);
          dot(px, tip, color, !r && Math.floor(focus) === i ? .23 : .14);
          number(v, px, tip, color);
          if (bar && merge && land < 1) {
            const q = d.ramp(age, 2.1 + i * .16, .85);
            const dest = px + q * (bin(k) - px);
            const foot = y + q * (base - y) - (i === 2 && sum(k) ? amp * stack : 0);
            const end = foot - v * amp * (sum(k) ? 1 : 1 - stack);
            c.globalAlpha = q * (1 - land);
            line(dest, foot, dest, end, 'teal', .22);
            dot(dest, end, 'teal');
          }
          c.restore();
        });
      }
      if (k < 0) return;
      d.plate(s, 'Add', left / 2, base - .45 * l, {color: 'teal'});
      line(left, base, left + span, base, 'steel');
      for (let j = 0; j <= 2; j++) {
        const px = bin(j);
        d.label(s, box, String(j), px, base + .75 * l);
        if (j > k || (j === k && !land)) continue;
        c.save();
        c.globalAlpha = j === k ? land : 1;
        const y = base;
        const top = y - sum(j) * amp;
        line(px, y, px, top, 'teal', .24);
        dot(px, top, 'teal');
        number(sum(j), px, top, 'teal');
        c.restore();
      }
    }
  });
})();
