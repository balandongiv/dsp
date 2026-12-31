// composition: Two advancing cosine paths meet at each shutter flash above a rate scale.
(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;

  Scene.register('aliasing-recall', {
    draw({surface: s, stage, since, values}, t) {
      const {w, l, x, y, text, line, dot, ruler} = G41Frame(s);
      const fast = 70;
      const slow = fs - fast;
      const span = 10;
      const p = d.loop(t, 3) / 3;
      const cy = y(.35);
      const height = (f, n) => cy - y(.17) * Math.cos(2 * Math.PI * f * n / fs);
      text(fast + ' Hz', x(.14), y(.08), 'blue');
      if (stage === 2) text(slow + ' Hz', x(.86), y(.08), 'blue');
      text('Same samples', x(.5), y(.08));
      line([[x(0), cy], [x(1), cy]], s.grid);
      for (const f of stage === 2 ? [fast, slow] : [fast]) {
        const points = [];
        for (let i = 0; i <= 300; i++) {
          points.push([x(i / 300), height(f, span * i / 300)]);
        }
        const dash = f === fast ? [] : d.DASH;
        line(points, s.edge, .1, dash);
        line(points.slice(0, Math.floor(300 * p) + 1), s.blue, .12, dash);
        dot(x(p), height(f, p * span), .14 * l, s.orange);
      }
      for (let i = 0; i <= span; i++) {
        const a = x(i / span);
        const b = height(fast, i);
        if (i <= p * span) dot(a, b, .15 * l, s.deep);
        if (p * span - i < .25 && i <= p * span) {
          line([[a, y(.15)], [a, y(.55)]], s.orange, .06, d.DASH);
        }
      }
      line([[x(0), y(.57)], [x(1), y(.57)]], s.ink);
      text(0, x(0), y(.57) + .75 * l);
      text(span / fs, x(1), y(.57) + .75 * l);
      text('Time (s)', x(.5), y(.57) + .75 * l);
      if (stage === 2) {
        ruler(y(.77), 1, fs, [0, slow, fast, fs]);
        const a = x(slow / fs);
        line([[a, y(.69)], [a, y(.77)]], s.orange, .12);
        dot(a, y(.69), .15 * l, s.orange);
      }
      text('Slowed playback', w / 2, y(.93));
    },
  });
})();

