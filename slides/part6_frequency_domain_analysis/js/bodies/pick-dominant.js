// composition: A descending guide selects the tallest peak inside expanding brackets.
(() => {
  'use strict';

  const d = DspKit;
  const record = d.Records.A;
  const {freqs, values} = d.amplitude(record.samples, record.fs);
  const peaks = Array.from(freqs, (x, i) => ({x, y: +values[i].toFixed(8)}))
    .filter(p => p.x <= 10 && p.y > 0);
  const winner = peaks.reduce((a, b) => a.y > b.y ? a : b);
  peaks[1].color = 'orange';
  const axes = {x: [0, 10, [0, 3, 5, 8, 10], 'Frequency (Hz)'], y: [0, winner.y, [0, 1, 2]]};

  Scene.register('pick-dominant', {
    draw({surface: s, stage, since}, t) {
      const {ctx, w, h, label: l} = s;
      const box = {x: .55 * l, y: .45 * l, w: w - 1.1 * l, h: h - .9 * l};
      d.card(s, box);
      d.label(s, box, 'Amplitude (units)', w / 2, 1.3 * l);
      const chart = d.axes(s, {x: l, y: 3.2 * l, w: w - 2 * l, h: h - 3.8 * l}, axes);
      const {X, Y} = chart;
      const comparing = stage >= 2;
      const build = comparing ? 1 : d.ramp(since, 0, 1.4);
      const bracketY = Y(0) - .46 * l;
      const left = X(peaks[0].x * (1 - build));
      const right = X(peaks[1].x + (10 - peaks[1].x) * build);
      ctx.save();
      ctx.globalAlpha = comparing ? .75 : .77 + .23 * Math.cos(t * 2);
      // The two caps stay put once the selection covers the full band.
      for (const x of [left, right]) {
        const cap = l * (comparing ? .19 : .19 + .05 * Math.cos(t * 2));
        ctx.strokeStyle = s.mid;
        ctx.lineWidth = .07 * l;
        ctx.beginPath();
        ctx.moveTo(x, bracketY - cap);
        ctx.lineTo(x, bracketY + cap);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.moveTo(left, bracketY);
      ctx.lineTo(right, bracketY);
      ctx.stroke();
      if (!comparing && build === 1) {
        const travel = d.loop(t, 3.9) / 3.9;
        const middle = (left + right) / 2;
        const from = Math.max(0, travel - .17);
        ctx.lineWidth = .145 * l;
        ctx.beginPath();
        for (const cap of [left, right]) {
          ctx.moveTo(middle + (cap - middle) * from, bracketY);
          ctx.lineTo(middle + (cap - middle) * travel, bracketY);
        }
        ctx.stroke();
      }
      ctx.restore();
      d.stems(s, chart, peaks, {growth: build});
      if (!comparing) return;

      const cycle = since < 2 ? since : d.loop(since - 2, 4.7);
      const reach = d.ramp(cycle, 0, 1);
      const drop = d.ramp(cycle, 1, .9);
      const top = Y(winner.y);
      const level = top - .7 * l * (1 - reach);
      const x = X(winner.x);
      ctx.save();
      ctx.strokeStyle = s.ink;
      ctx.lineWidth = .065 * l;
      ctx.setLineDash(d.DASH);
      ctx.beginPath();
      ctx.moveTo(left, level);
      ctx.lineTo(right, level);
      ctx.stroke();
      ctx.restore();
      if (reach === 1 || since >= 2) d.plate(s, winner.x + ' Hz', x, top - 1.17 * l, {color: 'blue'});
      if (cycle >= 1 || since >= 2) {
        ctx.strokeStyle = s.mid;
        ctx.lineWidth = .09 * l;
        ctx.beginPath();
        ctx.moveTo(x - .19 * l, Y(0) - .16 * l);
        ctx.lineTo(x, Y(0));
        ctx.lineTo(x + .19 * l, Y(0) - .16 * l);
        ctx.stroke();
      }
      if (cycle >= 1) {
        ctx.fillStyle = s.card;
        ctx.strokeStyle = s.blue;
        ctx.lineWidth = .085 * l;
        ctx.beginPath();
        ctx.arc(x, top + (Y(0) - top) * drop, .15 * l, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      }
    },
  });
})();
