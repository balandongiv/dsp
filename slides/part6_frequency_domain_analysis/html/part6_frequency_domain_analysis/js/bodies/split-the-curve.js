// composition: A shared time cursor stacks signed component heights on the original trace.
Scene.register('split-the-curve', {
  draw(api, t) {
    const s = api.surface;
    const {panel, line, dot, plot} = window.G21;
    const label = panel(s);
    const l = s.label;
    const {parts, fn} = DspKit.Records.A;
    const peak = fn(0);
    const x = 2.8 * l;
    const w = s.w - x - l;
    const split = api.stage > 1;
    const lane = (s.h - (split ? 7.2 : 5.5) * l) / (split ? 3 : 1);
    const y = 2 * l + lane / 2;
    const scale = lane * .46 / peak;
    const p = t % 3 / 3;
    const cursor = x + p * w;
    label('Original', s.w / 2, 1.35 * l);
    if (split) label('Components', s.w / 2, 2.85 * l + lane);
    const rows = split ? [fn, ...parts] : [fn];
    const colors = [s.ink, s.blue, s.orange];
    rows.forEach((wave, i) => {
      const mid = y + i * lane + (i ? 1.7 * l : 0);
      line(s, [[x, mid], [x + w, mid]], s.steel);
      if (split || t >= 3) {
        line(s, [[cursor, mid - lane / 2], [cursor, mid + lane / 2]], s.steel, .05, true);
      }
      plot(s, x, w, mid, scale, wave, p, colors[i]);
      if (i) line(s, [[cursor, mid], [cursor, mid - scale * wave(p)]], colors[i], .23, i === 2);
    });
    if (split) {
      const a = y - scale * parts[0](p);
      const b = y - scale * fn(p);
      const offset = api.stage === 3 ? 1 - DspKit.ramp(api.since, 0, .8) : 1;
      const px = cursor + Math.cos(Math.PI * p) * offset * .5 * l;
      line(s, [[px, y], [px, a]], s.blue, .24);
      line(s, [[px, a], [px, b]], s.orange, .24, true);
      dot(s, px, a, s.blue, .15);
      dot(s, cursor, b, s.ink);
    }
    label(peak, x - 1.3 * l, y - peak * scale);
    label('−' + peak, x - 1.3 * l, y + peak * scale);
    const foot = s.h - 2.75 * l;
    label(0, x, foot);
    label(.5, x + w / 2, foot);
    label(1, x + w, foot);
    label('Time (s)', x + w * .2, foot + 1.4 * l);
    label('Slowed playback', x + w * .7, foot + 1.4 * l);
  }
});
