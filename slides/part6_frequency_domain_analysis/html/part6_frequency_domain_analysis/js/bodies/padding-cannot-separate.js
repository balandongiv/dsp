// composition: Twin peak profiles align while a second cursor plants denser dots.
(() => {
  const d = DspKit;
  const g = G42;
  const h = d.Records.H;
  const samples = h.samples(h.durations[0]);
  const guide = g.points(samples, h.fs, 8, 13, h.pad);
  const grids = [undefined, h.fs * 4].map(pad => g.points(samples, h.fs, 8, 13, pad));
  Scene.register('padding-cannot-separate', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const names = ['Original grid', 'Denser padded grid'];
      g.frame(s, 2).forEach((b, i) => {
        const offset = stage === 1 ? (1 - d.ramp(since, 0, 0.7)) * l * 0.6 : 0;
        const box = {...b, y: b.y + offset, h: b.h - l * 0.6};
        d.label(s, box, names[i], b.x + b.w / 2, box.y + l * 0.65);
        const a = g.plot(s, box, 1.4 * l, [8, 10, 11, 13], 1.5, false);
        d.label(s, box, 'Frequency (Hz)', b.x + b.w / 2, box.y + box.h - l * 0.45);
        d.curve(s, a, guide, {color: 'grey'});
        if (i && stage === 1) return;
        const p = i === stage - 1 ? Math.min(1, since / 2) : 1;
        const cursor = d.loop(t, 2) / 2;
        g.sweep(s, a, grids[i], p, i ? 'deep' : 'blue');
        if (p === 1) g.line(s, a.X(8 + 5 * cursor), a.Y(0), a.X(8 + 5 * cursor), a.Y(1.5), 'orange', true);
      });
    },
  });
})();
