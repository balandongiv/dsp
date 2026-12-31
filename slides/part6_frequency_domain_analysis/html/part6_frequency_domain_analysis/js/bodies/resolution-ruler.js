// composition: A stretching time bracket compresses a second set of frequency intervals.
(() => {
  'use strict';

  const d = DspKit;

  Scene.register('resolution-ruler', {
    draw({surface: s, stage, since, values}, t) {
      const {l, x, y, text, line, dot, ruler} = G41Frame(s);
      const p = stage === 1 ? d.ramp(since, 0, 2) : 1;
      const length = 1 + 3 * p;
      const q = stage === 2 ? d.ramp(since, 0, .85) : 0;
      const end = length / 4;
      text('Record length', x(.5), y(.075));
      ruler(y(.26), 1, 4, [0, 1, 2, 3, 4], ' s');
      d.bracket(s, {x: 0, y: 0, w: s.w, h: s.h}, x(0), x(end), y(.17));
      const pulse = d.loop(t, 2) / 2;
      dot(x(end * pulse), y(.215), .13 * l, s.orange);
      text('Bin spacing', x(.2), y(.45));
      const a = x(.84 - .18 * q);
      const b = y(.17 + .28 * q);
      if (q > .65) text('1 ÷', x(.49), y(.45));
      const duration = length.toFixed(stage === 1 && p < 1 ? 1 : 0);
      text(duration + ' s', a, b, 'blue');
      ruler(y(.62), 1, 4, [0, 1, 2, 3, 4], ' Hz');
      d.bracket(s, {x: 0, y: 0, w: s.w, h: s.h}, x(0), x(.25), y(.54));
      const spacing = 1 / length;
      const bottom = y(.85);
      line([[x(0), bottom], [x(1), bottom]], s.ink);
      for (let i = 0; i <= 4 * length; i++) {
        const tick = x(i * spacing / 4);
        line([[tick, bottom], [tick, bottom - .38 * l]], s.line, .055);
      }
      for (const i of [0, 1, 2, 3, 4]) text(i + ' Hz', x(i / 4), bottom + .75 * l);
      const size = .25 + (spacing / 4 - .25) * q;
      d.bracket(s, {x: 0, y: 0, w: s.w, h: s.h}, x(0), x(size), y(.765));
      if (q === 1) {
        const r = d.ramp(since, .85, .7);
        text(spacing + ' Hz', x(.88 - .59 * r), y(.45 + .29 * r), 'blue');
      }
      dot(x(pulse), bottom - .55 * l, .12 * l, s.orange);
    },
  });
})();

