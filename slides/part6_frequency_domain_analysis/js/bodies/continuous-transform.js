// composition: Paired continuous heights fold into signed areas above a frequency ruler.
Scene.register('continuous-transform', {
  draw(api, t) {
    const s = api.surface;
    const d = DspKit;
    const {panel, line, plot, dot} = window.G21;
    const label = panel(s);
    const l = s.label;
    const x = 1.5 * l;
    const w = s.w - 2 * x;
    const h = (s.h - 4.8 * l) / 4;
    const time = u => 3 * (u - .5);
    const pulse = u => Math.max(0, 1 - Math.abs(time(u)));
    const rate = 1 + Math.cos(Math.PI * t / 6);
    const wave = u => Math.cos(2 * Math.PI * rate * time(u));
    const product = u => pulse(u) * wave(u);
    const match = f => f ? (Math.sin(Math.PI * f) / (Math.PI * f)) ** 2 : 1;
    const p = d.loop(t, 3) / 3;
    const y = 2 * l + h * .6;
    const scale = h * .4;
    label('Continuous time', s.w / 2, 1.25 * l);
    for (let i = 0; i < 3; i++) {
      if (i === 2 && api.stage === 1) break;
      const base = y + i * h;
      line(s, [[x, base], [x + w, base]], s.ink);
      for (const sign of [-1, 1]) {
        const end = s.w / 2 + sign * w / 2;
        const back = end - sign * .4 * l;
        line(s, [[back, base - .2 * l], [end, base], [back, base + .2 * l]], s.ink);
      }
      plot(s, x, w, base, scale, [pulse, wave, product][i], p, [s.blue, s.teal, s.orange][i]);
    }
    const cursor = x + p * w;
    line(s, [[cursor, y - scale], [cursor, y + h * (api.stage - 1 + 1) + scale]], s.grey, .05, true);
    const base = s.h - 2.2 * l;
    line(s, [[x, base], [x + w, base]], s.ink);
    label('Test rate (Hz)', s.w / 2, s.h - l);
    label(0, x, s.h - l);
    label(2, x + w, s.h - l);
    const px = x + w * rate / 2;
    if (api.stage === 2) {
      label('Match', s.w * .8, base - h * .8, s.blue);
      plot(s, x, w, base, h * .8, u => match(2 * u), rate / 2, s.blue);
      const q = d.ramp(api.since, 0, 1.5);
      dot(s, cursor + q * (px - cursor), (1 - q) * (y + 2 * h) + q * (base - h * .8 * match(rate)));
    } else {
      dot(s, px, base);
    }
  }
});
