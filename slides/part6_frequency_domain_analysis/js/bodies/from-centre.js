// composition: A fixed height ruler transfers its half-span onto successive crests.
Scene.register('from-centre', {
  draw(api, t) {
    const s = api.surface;
    const {x, width, label, l, h, w} = G12.frame(s);
    const fn = DspKit.Records.A.parts[0];
    const peak = fn(0);
    const p = t % 3 / 3;
    const full = api.stage > 1 || t >= 3;
    const y = h/2 - 0.4*l;
    const height = h/2 - 4.2*l;
    label('Reading (units)', w/2, 1.55*l);
    const row = G12.plot(s, x, y, width, height, peak, fn, s.blue, p, full);
    const {dot, line, X, Y} = row;
    for (const a of [-peak, 0, peak]) {
      label(a > 0 ? '+'+a : String(a), x-l, Y(a));
      if (a && (full || p >= (a < 0 ? 1/6 : 0))) dot(0, a, s.blue);
    }
    if (api.stage < 2) return;
    const rise = api.stage === 2 ? DspKit.ramp(api.since, 0, 1) : 1;
    const transfer = api.stage === 3 ? DspKit.ramp(api.since, 0, 1) : 0;
    const crest = Math.min(2, Math.floor(p*3))/3;
    const a = 0.075 + (crest - 0.075)*transfer;
    const cap = 0.35*l/width;
    const bracket = (at, low, high, color, dash) => {
      line(at, low, at, high, color, dash, 0.12*l);
      for (const v of [low, high]) line(at-cap, v, at+cap, v, color);
    };
    bracket(a, 0, peak*rise, s.orange);
    if (api.stage === 3) bracket(0.94, -peak, peak, s.deep, DspKit.DASH);
    if (rise === 1) {
      const move = api.stage === 2 ? DspKit.ramp(api.since, 1, 0.7) : 1;
      DspKit.plate(s, peak+' units', X(a)+(w*0.81-X(a))*move, Y(peak)+(1.55*l-Y(peak))*move, {alpha: move});
    }
  },
});

