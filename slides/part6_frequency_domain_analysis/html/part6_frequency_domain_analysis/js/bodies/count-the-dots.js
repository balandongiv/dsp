// composition: Two adjacent dot strips feed a running count beneath a joining brace.
(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;

  Scene.register('count-the-dots', {
    draw({surface: s, stage, since, values}, t) {
      const {w, h, l, x, y, width, text, line, dot} = G41Frame(s);
      const p = stage === 1 ? 1 + d.loop(since, 1) : d.loop(since, 2);
      const extent = stage === 1 ? 1 + d.ramp(since, 0, 1) : 2;
      const count = Math.ceil(fs * Math.min(p, extent));
      const row = y(.36);
      text('Sampling frequency', x(.25), y(.08));
      text('Duration', x(.78), y(.08));
      text(fs + ' samples/s', x(.25), y(.17), 'blue');
      text(extent.toFixed(1) + ' s', x(.78), y(.17));
      for (let j = 0; j < 2; j++) {
        const fraction = Math.min(1, extent - j);
        if (fraction === 0) continue;
        const box = {x: x(j / 2), y: row - .65 * l, w: width * fraction / 2, h: 1.3 * l};
        d.card(s, box, {fill: 'card', line: 'line'});
        for (let i = 0; i < fs * fraction; i++) {
          const n = fs * j + i;
          const a = x((n + .5) / (2 * fs));
          dot(a, row, width / (6 * fs), n < count ? s.blue : s.steel);
        }
      }
      const head = x(Math.min(p, extent) / 2);
      line([[head, row - .75 * l], [head, row + .75 * l]], s.orange, .11);
      if (stage === 2) d.bracket(s, {x: 0, y: 0, w: s.w, h: s.h}, x(0), x(1), y(.49));
      const tray = {x: x(.16), y: y(.69), w: width * .68, h: y(.24)};
      d.card(s, tray, {fill: 'pale', line: 'line'});
      text('Count N', x(.5), y(.755));
      if (stage === 1 || since >= 1) text(count, x(.5), y(.865), 'blue');
      if (stage === 2) {
        const q = d.ramp(since, 0, 1);
        if (q < 1) text(fs * 2, x(.5 + .29 * Math.sin(Math.PI * q)), y(.56 + .305 * q), 'blue');
      }
    },
  });
})();

