// composition: A square outline frames a growing sum above four harmonic lanes.
Scene.register('odd-series', {
  draw(api) {
    const s = api.surface;
    const d = DspKit;
    const {panel, plot, line} = window.G21;
    const label = panel(s);
    const l = s.label;
    const x = 3.7 * l;
    const w = s.w - x - l;
    const record = d.Records.D;
    const orders = [1, 3, 5, 7];
    const colors = [s.blue, s.orange, s.purple, s.teal];
    const p = d.loop(api.since, 3) / 3;
    const count = api.stage === 1 ? 1 : Math.min(4, 2 + Math.floor(api.since / 3));
    const k = orders[count - 1];
    const space = s.h - 5.6 * l;
    const hero = space * (count === 1 ? .69 : .46);
    const y = 2 * l + hero / 2;
    const scale = hero / 2.9;
    label('Target', s.w * .17, 1.35 * l);
    label('Sum', s.w * .4, 1.35 * l, s.blue);
    label('Slowed playback', s.w * .73, 1.35 * l);
    line(s, [[x, y], [x + w, y]], s.steel);
    line(s, [[x, y - scale], [x + w / 2, y - scale], [x + w / 2, y + scale],
      [x + w, y + scale]], s.ink, .1, true);
    plot(s, x, w, y, scale, record.fn(k), p, s.blue);
    const lane = (space - hero) / count;
    const gain = lane * .45 / record.amplitude(1);
    for (let i = 0; i < count; i++) {
      const order = orders[i];
      const mid = 2 * l + hero + lane * (i + .5);
      const a = record.amplitude(order);
      line(s, [[x, mid], [x + w, mid]], s.steel);
      plot(s, x, w, mid, gain, u => a * Math.sin(2 * Math.PI * order * u), p, colors[i]);
      label(a.toFixed(2), x / 2, mid, colors[i]);
    }
    const foot = s.h - 1.35 * l;
    label('One cycle', x + w / 2, foot);
    label('0', x, foot);
    label('1', x + w, foot);
    const age = api.since - Math.max(0, count - 2) * 3;
    const q = d.ramp(age, 0, .8);
    const formula = s.h - 2.9 * l;
    const center = s.w / 2;
    if (q === 1) {
      label('4 ÷ (π × ' + k + ')', center, formula);
    } else {
      label('4 ÷ (π ×', center - 1.6 * l, formula);
      label(k, center + 1.65 * l, formula + (1 - q) * .65 * l, colors[count - 1]);
      label(')', center + 2.65 * l, formula);
    }
  }
});
