// composition: One record branches into mirrored spectra that slide into alignment.
Scene.register('same-transform', {
  draw(api, t) {
    const d = DspKit;
    const s = api.surface;
    const {panel, dot, line} = window.G21;
    const label = panel(s);
    const l = s.label;
    const row = d.Records.B.samples.find(v => Math.abs(d.amplitude(v, 4).values[1] - 1) < 1e-7);
    const values = d.amplitude(row, row.length).values;
    const source = s.h * .17;
    const base = s.h - 3.4 * l;
    const top = s.h * .58;
    const width = s.w * .35;
    const colors = [s.blue, s.orange];
    const p = d.loop(t, 3) / 3;
    const grow = api.stage === 2 ? d.ramp(api.since, 0, 1) : 0;
    const merge = api.stage === 2 ? d.ramp(api.since, 1.4, 1.4) : 0;
    line(s, [[s.w * .2, source], [s.w * .8, source]], s.ink);
    row.forEach((v, i) => {
      const x = s.w * (.2 + .2 * i);
      const y = source - v * s.h * .09;
      line(s, [[x, source], [x, y]], s.blue, .12);
      dot(s, x, y, s.blue);
      for (let j = 0; j < 2; j++) {
        const center = s.w * (.25 + .5 * j);
        const dest = center + width * ((j ? i % 2 * 2 + Math.floor(i / 2) : i) / 3 - .5);
        const end = top - 1.8 * l;
        line(s, [[x, y], [dest, end]], s.edge, .05, j === 1);
        dot(s, x + p * (dest - x), y + p * (end - y), colors[j], .15);
      }
    });
    for (let j = 0; j < 2; j++) {
      const center = s.w * (.25 + .5 * j);
      label(j ? 'FFT' : 'Direct DFT', center, top - l, colors[j]);
      const mid = center + merge * (s.w / 2 - center);
      const left = mid - width / 2;
      if (j === 0 || merge === 0) {
        line(s, [[left, top], [left, base], [left + width, base]], s.ink);
        label(1, left - .8 * l, top);
        label(0, left - .8 * l, base);
        for (let i = 0; i < 3; i++) label(i, left + width * i / 2, base + l);
      }
      if (grow > 0) {
        const y = base - (base - top) * values[1] * grow;
        line(s, [[mid, base], [mid, y]], colors[j], j ? .12 : .2, j === 1);
        dot(s, mid, y, colors[j], j ? .16 : .26);
      }
    }
    label('Cycles per record', s.w / 2, s.h - l);
  }
});
