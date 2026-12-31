// composition: Two ten-row sample strips stamp into a common count tray.
(() => {
  'use strict';

  const d = DspKit;
  const rate = d.Records.E.fs;
  const columns = 10;
  const rows = rate / columns;

  Scene.register('count-the-dots', {
    draw({surface: s, stage, since}) {
      const {ctx, label: l, w, h} = s;
      const frame = {x: 0, y: 0, w, h};
      const margin = .6 * l;
      const stripWidth = (w - 3 * margin) / 2;
      const top = Math.max(3.95 * l, h * .29);
      const bottom = h - 4.75 * l;
      const first = stage === 1 ? rate + Math.min(rate, Math.floor(rate * since)) : 2 * rate;
      const duration = (first / rate).toFixed(2).replace(/0$/, '');
      const replay = d.loop(since, stage === 1 ? 2.65 : 3.15);
      const progress = since < 1 ? first - rate : rate * replay / (stage === 1 ? 2.65 : 1.575);
      const cursor = stage === 1 || since < 1 ? rate + Math.min(progress, rate) : progress;
      const label = (value, x, y, color) => d.label(s, frame, value, x, y, {color});

      label('Sampling frequency', margin + stripWidth / 2, 1.05 * l);
      label(rate + ' samples/s', margin + stripWidth / 2, 2.55 * l, 'blue');
      label('Duration', w - margin - stripWidth / 2, 1.05 * l);
      label(duration + ' s', w - margin - stripWidth / 2, 2.55 * l, 'blue');

      for (let strip = 0; strip < 2; strip++) {
        const x = margin + strip * (stripWidth + margin);
        const box = {x, y: top, w: stripWidth, h: bottom - top};
        d.card(s, box, {fill: 'card', line: 'line'});
        const dx = stripWidth / (columns + 1);
        const dy = box.h / (rows + 1);
        const radius = Math.min(dx, dy, l * .27) * .36;
        ctx.fillStyle = s.mid;
        ctx.beginPath();
        for (let i = 0; i < Math.min(rate, first - strip * rate); i++) {
          const px = x + dx * (1 + Math.floor(i / rows));
          const py = top + dy * (1 + i % rows);
          ctx.moveTo(px + radius, py);
          ctx.arc(px, py, radius, 0, 2 * Math.PI);
        }
        ctx.fill();

        if (cursor >= strip * rate && cursor <= (strip + 1) * rate) {
          const local = cursor - strip * rate;
          const head = x + dx * (.5 + columns * local / rate);
          ctx.strokeStyle = s.orange;
          ctx.lineWidth = .09 * l;
          ctx.beginPath();
          ctx.moveTo(head, top + .22 * l);
          ctx.lineTo(head, bottom - .22 * l);
          ctx.stroke();
        }
      }

      if (stage >= 2) {
        const join = d.ramp(since, 0, .75);
        const span = join * (w / 2 - margin);
        if (span > 0) d.bracket(s, frame, w / 2 - span, w / 2 + span, bottom + .85 * l);
      }
      const tray = {x: w * .22, y: h - 3.1 * l, w: w * .56, h: 2.5 * l};
      d.card(s, tray, {fill: 'pale', line: 'line'});
      label('Count N', w / 2 - 1.2 * l, h - 1.85 * l);
      label(first, w / 2 + 2.55 * l, h - 1.85 * l, 'blue');
    },
  });
})();
