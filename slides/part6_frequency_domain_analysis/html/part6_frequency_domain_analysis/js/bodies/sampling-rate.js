// composition: A travelling print head stamps grouped dots above a digital recorder.
(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;

  Scene.register('sampling-rate', {
    draw({surface: s, stage, since, values}, t) {
      const {ctx, w, h, l, x, y, width, text, line, dot} = G41Frame(s);
      const p = d.loop(t, 3) / 3;
      const q = stage === 2 ? d.ramp(since, 0, 1) : 0;
      const row = y(.34);
      const seconds = d.Records.E.seconds;
      const count = fs * seconds;
      const r = width / count * .36;
      text('Time (s)', w / 2, y(.07));
      line([[x(0), y(.16)], [x(1), y(.16)]], s.ink);
      text(0, x(0), y(.16) + .72 * l);
      text(seconds, x(1), y(.16) + .72 * l);
      d.bracket(s, {x: 0, y: 0, w: s.w, h: s.h}, x(0), x(1), y(.255));
      for (let i = 0; i < count; i++) {
        const a = x(i / count);
        dot(a, row, r, i <= p * count ? s.blue : s.steel);
      }
      const group = Math.min(9, Math.floor(p * 10)) / 10;
      ctx.strokeStyle = s.line;
      ctx.lineWidth = .06 * l;
      ctx.strokeRect(x(group) - r, row - .42 * l, width * .1, .84 * l);
      line([[x(p), row - .55 * l], [x(p), row + .55 * l]], s.orange, .12);
      text('Sample dots', x(.25), y(.46));
      text('Slowed playback', x(.76), y(.46));
      const mid = y(.65);
      const lerp = (a, b) => a + (b - a) * q;
      text(count, lerp(x(.18), x(.32)), lerp(y(.55), mid), 'blue');
      text(seconds + ' s', lerp(x(.82), x(.68)), lerp(y(.55), mid));
      if (q > .7) text('÷', w / 2, mid);
      const panel = {x: x(.2), y: y(.78), w: width * .6, h: y(.17)};
      d.card(s, panel, {fill: 'pale', line: 'line'});
      for (let i = 0; i < 3; i++) dot(x(.225 + i * .017), y(.865), .11 * l, i < p * 3 ? s.mid : s.edge);
      if (q === 1) {
        const landing = d.ramp(since, 1, .65);
        text(fs + ' samples/s', w / 2, y(.815) + (y(.865) - y(.815)) * landing, 'blue');
      } else {
        line([[x(.42), y(.865)], [x(.68), y(.865)]], s.deep, .1);
      }
    },
  });
})();

