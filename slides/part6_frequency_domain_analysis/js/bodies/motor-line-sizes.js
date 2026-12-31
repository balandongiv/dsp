// composition: A finned motor turns as three equal frequency spans reveal harmonic stems.
(() => {
  'use strict';

  const d = DspKit;
  const motor = d.Records.K;
  const speed = motor.rpm / 60;
  const spectrum = d.amplitude(motor.samples, motor.fs);
  const harmonics = ['blue', 'orange', 'purple'].map((color, i) => {
    const x = speed * (i + 1);
    return {x, y: +spectrum.values[x * motor.seconds].toFixed(2), color};
  });
  const axes = {x: [0, 80, [0, ...harmonics.map(p => p.x)], 'Frequency (Hz)'], y: [0, 1, [0, .5, 1]]};

  function drawMotor(s, x, y, u, angle) {
    const {ctx, label: l} = s;
    const rect = (left, top, w, h, fill) => {
      ctx.beginPath();
      ctx.roundRect(x + left * u, y + top * u, w * u, h * u, .13 * u);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = s.line;
      ctx.lineWidth = .07 * l;
      ctx.stroke();
    };
    for (const foot of [-3.8, .6]) {
      rect(foot, 1.4, 1.25, 1.25, s.deep);
      rect(foot - .45, 2.45, 2.15, .38, s.pale);
      rect(foot + .4, 2.34, .45, .18, s.mid);
    }
    rect(-4.6, -1.75, 1.1, 3.5, s.pale);
    rect(-3.9, -2.1, 5.9, 4.2, s.pale);
    rect(-3.6, -3.15, 2.25, 1.05, s.card);
    rect(-3.8, -3.35, 2.65, .28, s.pale);
    rect(-3.28, -2.85, .23, .23, s.deep);
    rect(-1.95, -2.85, .23, .23, s.deep);
    for (let i = 0; i < 8; i++) rect(-3.65, -1.83 + i * .49, 4.65, .22, i % 2 ? s.card : s.mid);
    rect(1.15, -2.22, .94, 4.44, s.card);
    rect(2.09, -.68, 1.9, 1.36, s.pale);
    rect(2.38, -.83, .35, 1.66, s.mid);
    const r = 1.36 * u;
    d.shaft(s, {x: x + 4 * u - r, y: y - r, w: 2 * r, h: 2 * r}, angle);
  }

  Scene.register('motor-line-sizes', {
    draw({surface: s, stage, since}, t) {
      const {ctx, w, h, label: l} = s;
      const narrow = w < 22 * l;
      const box = {x: .55 * l, y: .55 * l, w: w - 1.1 * l, h: h - 1.1 * l};
      const plotLeft = narrow ? box.x : Math.max(.285 * w, 9.7 * l);
      const plotBottom = narrow ? h - 5.4 * l : box.y + box.h;
      const card = {x: plotLeft, y: box.y, w: w - plotLeft - box.x, h: plotBottom - box.y};
      d.card(s, card);
      d.label(s, card, 'Amplitude (units)', card.x + card.w / 2, 1.37 * l);
      const chart = d.axes(s, {
        x: plotLeft + .48 * l, y: 3.2 * l, w: card.w - .96 * l, h: plotBottom - 3.5 * l,
      }, axes);
      const {X, Y} = chart;
      const motorX = narrow ? .28 * w : plotLeft / 2;
      const motorY = narrow ? h - 2.75 * l : .49 * h;
      const size = narrow ? .65 * l : .67 * l;
      drawMotor(s, motorX, motorY, size, t * 2 * Math.PI);
      const labelX = narrow ? .74 * w : motorX;
      const labelY = narrow ? motorY - .75 * l : motorY + 3.2 * size + l;
      d.label(s, box, speed + ' Hz', labelX, labelY, {color: 'blue'});
      d.label(s, box, 'Slowed playback', labelX, labelY + 1.35 * l);

      const bracketY = Y(0) - .45 * l;
      const reading = stage >= 2;
      for (const [i, point] of harmonics.entries()) {
        const start = i * .85;
        const span = reading ? 1 : d.ramp(since, start, .75);
        if (span > 0) d.bracket(s, card, X(i * speed), X((i + span) * speed), bracketY);
      }
      d.stems(s, chart, harmonics, {growth: i => reading ? 1 : d.ramp(since, .6 + i * .85, .75)});
      for (const [i, {x, y, color}] of harmonics.entries()) {
        if (!reading && since < .6 + i * .85) continue;
        d.label(s, card, (i + 1) + '×', X(x), Y(y) - 1.22 * l, {color});
        if (!reading) continue;

        const reveal = d.ramp(since, i * .38, .55);
        if (reveal === 0) continue;
        const tagX = X(x) - 1.61 * l;
        ctx.save();
        ctx.strokeStyle = s[color];
        ctx.lineWidth = .065 * l;
        ctx.setLineDash(d.DASH);
        ctx.beginPath();
        ctx.moveTo(X(x) - .2 * l, Y(y));
        ctx.lineTo(X(x) - (.2 + .48 * reveal) * l, Y(y));
        ctx.stroke();
        ctx.restore();
        if (reveal === 1) d.label(s, card, String(y), tagX, Y(y), {color});
      }
    },
  });
})();
