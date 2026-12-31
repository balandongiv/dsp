// composition: Four samples fan into product grids and two spectra converge.
(() => {
  const d = DspKit;
  const row = d.Records.B.samples[0];
  const direct = d.amplitude(row, 4).values;
  const [even, odd] = [0, 1].map(i => d.dft([row[i], row[i + 2]]));
  const fft = [0, 1, 2].map(k => {
    const a = k * Math.PI / 2;
    const b = odd.re[k % 2];
    return Math.hypot(even.re[k % 2] + b * Math.cos(a), b * Math.sin(a)) * (k === 1 ? .5 : .25);
  });

  Scene.register('same-transform', {
    draw({surface: s, stage, since}, t) {
      const {panel, line, dot} = window.G21;
      const label = panel(s);
      const {w, h, label: L} = s;
      const base = h - 3.1 * L;
      const top = h * .635;
      const size = Math.min(w * .105, h * .078);
      const wide = Math.min(w * .098, 2 * size);
      const y = h * .325;
      const source = h * .11;
      const merge = stage === 2 ? d.ramp(since, 1.05, 1.2) : 0;
      const grow = stage === 2 ? d.ramp(since, 0, .85) : 0;
      const scan = d.loop(t, 3) / 3;
      const cursor = w * (.2 + .6 * scan);
      line(s, [[cursor, source - h * .044], [cursor, source + h * .044]], s.steel, .06, d.DASH);

      const centers = [w * .25, w * .75];
      line(s, [[w * .2, source], [w * .8, source]], s.ink);
      row.forEach((v, i) => {
        const x = w * (.2 + .2 * i);
        const tip = source - v * h * .044;
        line(s, [[x, source], [x, tip]], s.blue, .13);
        dot(s, x, tip, s.blue);
        centers.forEach((center, j) => {
          const col = j ? i % 2 * 2 + Math.floor(i / 2) : i;
          const dest = center + (col - 1.5) * wide + (j ? (col < 2 ? -1 : 1) * wide * .2 : 0);
          const end = y - (j ? 1 : 2) * size;
          const progress = d.stagger(since, i, .48, .45);
          if (stage !== 1 || progress === 1 || progress === 0) return;
          dot(s, x + (dest - x) * progress, tip + (end - tip) * progress, j ? s.orange : s.blue, .15);
        });
      });
      centers.forEach((center, j) => {
        const color = j ? s.orange : s.blue;
        const values = j ? fft : direct;
        const cells = j ? 2 : 4;
        const active = Math.floor(scan * 4);
        for (let col = 0; col < 4; col++) {
          const n = j ? col % 2 * 2 + Math.floor(col / 2) : col;
          const x = center + (col - 1.5) * wide + (j ? (col < 2 ? -1 : 1) * wide * .2 : 0);
          for (let k = 0; k < cells; k++) {
            const a = 2 * Math.PI * k * (j ? col % 2 : n) / cells;
            const v = row[n] * Math.cos(a);
            const z = y + (k - (cells - 1) / 2) * size;
            const box = {x: x - wide * .46, y: z - size * .46, w: wide * .92, h: size * .92};
            d.card(s, box, {fill: n === active ? 'pale' : 'card', radius: .08});
            if (stage === 1 && since < n * .48 + .45) continue;
            line(s, [[x, z], [x, z - v * size * .34]], color, .1, j);
            dot(s, x, z - v * size * .34, color, .11);
          }
        }
        if (j && (stage > 1 || since >= 1.89)) {
          line(s, [[center - wide * 1.2, y + size], [center, y + size * 1.45], [center + wide * 1.2, y + size]], color);
          dot(s, center, y + size * 1.45, color);
        }
        label(j ? 'FFT' : 'Direct DFT', center, h * .535, color);
        const mid = j ? w * (.75 - .25 * merge) : w / 2;
        const left = w * .23;
        if (!j) {
          line(s, [[left, top], [left, base], [w - left, base]], s.ink);
          label(1, left - L, top);
          label(0, left - L, base);
          for (let i = 0; i < 3; i++) label(i, left + w * .27 * i, base + L * 1.15);
        }
        if (grow && (!j || since > .65)) {
          const tip = base - (base - top) * values[1] * (j ? d.ramp(since, .65, .85) : grow);
          line(s, [[mid, base], [mid, tip]], color, j ? .12 : .23, j);
          dot(s, mid, tip, color, j ? .14 : .25);
        }
      });
      label('Cycles per record', w / 2, h - L);
    },
  });
})();
