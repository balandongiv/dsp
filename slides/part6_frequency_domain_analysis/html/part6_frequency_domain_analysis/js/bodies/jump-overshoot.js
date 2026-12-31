// composition: Magnified rising edge with a moving peak bracket above the plateau.
Scene.register('jump-overshoot', {
  draw(api, t) {
    const s = api.surface;
    const d = DspKit;
    const {panel, line, dot, plot} = window.G21;
    const label = panel(s);
    const l = s.label;
    const x = 1.4 * l;
    const w = s.w - 2 * x;
    const y = s.h * .55;
    const scale = (s.h - 7 * l) / 2.8;
    const order = api.stage === 1 ? 1 : Math.min(49, 3 + 2 * Math.floor(api.since / 2));
    const fn = d.Records.D.fn(order);
    const peak = 1 / (2 * (order + 1));
    const px = x + w * (.5 + 2 * peak);
    const py = y - scale * fn(peak);
    const p = d.loop(api.stage === 1 ? t : api.since, 2) / 2;
    label('Near the jump', s.w / 2, 1.2 * l);
    label('Target height 1', s.w * .27, 2.6 * l);
    label('Sum', s.w * .77, 2.6 * l, s.blue);
    line(s, [[x, y], [x + w, y]], s.edge);
    line(s, [[x, y + scale], [s.w / 2, y + scale], [s.w / 2, y - scale],
      [x + w, y - scale]], s.ink, .1, true);
    plot(s, x, w, y, scale, u => fn((u - .5) / 2), p, s.blue, 500);
    line(s, [[px, py], [px, y - scale]], s.orange, .1);
    dot(s, px, py);
    label(fn(peak).toFixed(2), Math.min(px, s.w - 2.4 * l), py - l, s.orange);
    label(order, s.w * .2, s.h - 1.2 * l);
    label('Slowed playback', s.w * .64, s.h - 1.2 * l);
  }
});
