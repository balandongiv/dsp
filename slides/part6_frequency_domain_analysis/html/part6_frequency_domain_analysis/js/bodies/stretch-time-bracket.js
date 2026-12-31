// composition: A growing sinusoid crosses a fixed midpoint with its sample counter.
(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;

  Scene.register('stretch-time-bracket', {
    draw({surface: s, stage, since, values}, t) {
      const {w, l, x, y, text, line, dot} = G41Frame(s);
      const frequency = d.Records.E.frequencies[0];
      const samples = d.Records.E.samples(frequency);
      const end = stage === 1 ? 1 : 2;
      const elapsed = d.loop(stage === 1 ? t : since, 1);
      const cursor = end - 1 + elapsed;
      const cy = y(.48);
      const height = value => cy - value * y(.22);
      const left = x(.08);
      const pos = seconds => left + (x(1) - left) * seconds / 2;
      text('Reading (units)', x(.5), y(.065));
      for (const value of [-1, 0, 1]) {
        const b = height(value);
        text(value, x(0), b);
        line([[left, b], [x(1), b]], value === 0 ? s.ink : s.grid, .05);
      }
      const points = [];
      for (let i = 0; i <= 600 * end; i++) {
        points.push([pos(i / 600), height(Math.sin(2 * Math.PI * frequency * i / 600))]);
      }
      line(points, s.edge, .1);
      line(points.slice(0, Math.floor(cursor * 600) + 1), s.blue, .11);
      for (let i = 0; i < end * fs; i++) {
        dot(pos(i / fs), height(samples[i % fs]), .09 * l, i < cursor * fs ? s.deep : s.steel);
      }
      const a = pos(cursor);
      line([[a, y(.225)], [a, y(.72)]], s.orange, .06, d.DASH);
      dot(a, height(Math.sin(2 * Math.PI * frequency * cursor)), .15 * l, s.orange);
      for (let i = 0; i <= 2; i++) text(i, pos(i), y(.79));
      text('Time (s)', w / 2, y(.93));
      const count = Math.ceil(cursor * fs);
      d.plate(s, String(count), Math.max(x(.1), Math.min(x(.91), a)), y(.165), {color: 'blue'});
    },
  });
})();

