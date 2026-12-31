// composition: Two tall profiles share a ruler while successive sweeps add coarse and dense samples.
(() => {
  const d = DspKit;
  const g = G42;
  const h = d.Records.H;
  const samples = h.samples(h.durations[0]);
  const guide = g.points(samples, h.fs, 8, 13, h.pad);
  const grids = [undefined, h.fs * 4].map(pad => g.points(samples, h.fs, 8, 13, pad));
  const names = ['Original grid', 'Denser padded grid'];
  const ticks = [8, 10, 11, 13];

  Scene.register('padding-cannot-separate', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const gap = 0.55 * l;
      const width = (s.w - 3 * gap) / 2;
      const full = {x: 0, y: 0, w: s.w, h: s.h};
      const movement = stage === 1 ? (1 - d.ramp(since, 0, 0.7)) * 0.55 * l : 0;
      const bottom = s.h - 4.1 * l;
      d.label(s, full, 'Frequency (Hz)', s.w / 2, s.h - l);

      names.forEach((name, i) => {
        const box = {x: gap + i * (width + gap), y: gap + i * movement, w: width, h: s.h - 2.7 * l - gap};
        d.card(s, box);
        d.label(s, box, name, box.x + width / 2, box.y + 0.98 * l);

        const left = box.x + 2.52 * l;
        const right = box.x + width - 0.92 * l;
        const top = box.y + 2.15 * l;
        const X = f => left + (right - left) * (f - 8) / 5;
        const Y = a => bottom - (bottom - top) * a / 1.5;
        for (const f of ticks) {
          g.line(s, X(f), top, X(f), bottom, f === 10 || f === 11 ? 'teal' : 'grid', f === 10 || f === 11);
          d.label(s, box, String(f), X(f), bottom + 0.95 * l);
        }
        g.line(s, left, top, right, top, 'grid');
        g.line(s, left, top, left, bottom, 'steel');
        g.line(s, left, bottom, right, bottom, 'steel');
        if (!i) {
          d.label(s, box, '1.5', left - 0.5 * l, top, {align: 'right'});
          d.label(s, box, '0', left - 0.5 * l, bottom, {align: 'right'});
        }
        const plot = {x: left, y: top, w: right - left, h: bottom - top};
        d.curve(s, {X, Y, plot}, guide, {color: 'blue', width: 0.13 * l});
        if (i && stage === 1) return;

        const active = i === stage - 1;
        const progress = active ? Math.min(1, since / 2) : 1;
        const cursor = 8 + 5 * (progress < 1 ? progress : d.loop(t, 2) / 2);
        for (const point of grids[i]) {
          if (point.x <= 8 + 5 * progress) g.dot(s, X(point.x), Y(point.y), 'deep', i ? 0.095 : 0.125);
        }
        if (active) {
          const index = Math.round((guide.length - 1) * (cursor - 8) / 5);
          const point = guide[index];
          g.dot(s, X(point.x), Y(point.y), 'orange', 0.135);
        }
      });
    },
  });
})();
