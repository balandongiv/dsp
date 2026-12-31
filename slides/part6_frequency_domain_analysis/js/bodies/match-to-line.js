// composition: Four cosine products descend into a tally above a single spectral line.
Scene.register('match-to-line', {
  draw(api, t) {
    const s = api.surface;
    const d = DspKit;
    const {panel, line, dot, tile} = window.G21;
    const label = panel(s);
    const l = s.label;
    const samples = d.Records.B.samples.find(row => Math.abs(d.amplitude(row, 4).values[1] - 1) < 1e-7);
    const n = samples.length;
    const test = d.tone(1);
    const products = Array.from(samples, (v, i) => Math.round(v * test(i / n)));
    const raw = products.reduce((sum, v) => sum + v, 0);
    const value = 2 * raw / n;
    const x = 2.8 * l;
    const w = s.w - x - 1.6 * l;
    const middle = x + w / 2;
    const base = s.h - 3.9 * l;
    const top = base - Math.max(2.1 * l, s.h * .17);
    const y = s.h * .15;
    const scale = y - l;
    const pos = i => x + w * i / (n - 1);
    const age = api.stage === 1 ? api.since : 5;
    const cursor = d.loop(t, 2) / 2 * (n - 1);
    line(s, [[x, y], [x + w, y]], s.steel);
    const wave = Array.from({length: 181}, (_, i) => [pos(i / 60), y - scale * test(i / 60 / n)]);
    line(s, wave, s.orange, .11, true);
    samples.forEach((v, i) => {
      line(s, [[pos(i), y], [pos(i), y - v * scale]], s.blue, .12);
      dot(s, pos(i), y - v * scale, s.blue);
    });
    dot(s, pos(cursor), y - scale * test(cursor / n), s.orange, .25);
    const row = Math.max(s.h * .37, 2 * y + .4 * l);
    const tally = s.h * .49;
    let sum = 0;
    products.forEach((v, i) => {
      if (age < i * 2 / 3) return;
      const q = d.stagger(age - 2, i, .48, .46);
      if (q === 1) {
        sum += v;
      } else {
        tile(s, pos(i) + (middle - pos(i)) * q, row + (tally - row) * q, v, s.blue);
      }
    });
    line(s, [[x, top], [x, base], [x + w, base]], s.ink);
    label('Size (units)', x + 2 * l, top - 1.3 * l);
    label('Cycles per record', middle, s.h - 1.35 * l);
    for (let j = 0; j <= 2; j++) label(j, x + w * j / 2, base + 1.15 * l);
    label(value, x - 1.2 * l, top);
    label(0, x - 1.2 * l, base);
    if (api.stage === 1) {
      if (age >= 2.46) tile(s, middle, tally, sum, s.orange);
      return;
    }
    label('2 × ' + raw + ' ÷ ' + n + ' = ' + value, middle, top - 3.25 * l);
    const q = d.ramp(api.since, 0, 1);
    const tip = base - q * (base - top);
    line(s, [[middle, base], [middle, tip]], s.blue, .15);
    dot(s, middle, tip, s.blue);
    tile(s, middle, top - (1.35 + .4 * (1 - q)) * l, value, s.blue);
  }
});
