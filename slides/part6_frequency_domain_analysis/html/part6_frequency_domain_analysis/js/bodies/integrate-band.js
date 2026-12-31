// composition: A descending bracket bounds the area swept under flat density.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('integrate-band', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const record = d.Records.J;
      const density = record.noiseDensity;
      const end = record.fs / 2;
      const width = end * .4;
      const {x, y} = plot('PSD (units²/Hz)', density * 2, h * .2, h - 5 * L, end, [0, 30, 70, 100]);
      const left = x((end - width) / 2);
      const right = x((end + width) / 2);
      const p = stage === 1 ? ramp() : 1;
      const q = stage === 2 ? ramp(0, 2) : 0;
      const v = mix(y(density * 2), y(density) - L * .45, p);
      const c = s.ctx;
      c.fillStyle = s.pale;
      c.fillRect(left, y(density), (right - left) * q, y(0) - y(density));
      line(x(0), y(density), x(end), y(density), s.blue, .15);
      span(left, right, v);
      tag('Selected band', w / 2, v + L * 1.25);
      for (const u of [left, right]) {
        line(u, y(density), u, mix(y(density), y(0), p), s.mid, .12);
      }
      const cursor = stage === 2 && q < 1 ? q : d.loop(t, 3) / 3;
      line(mix(left, right, cursor), y(density), mix(left, right, cursor), y(0), s.orange, .12);
      if (q === 1) {
        const total = +(density * width).toFixed(5);
        tag(density + ' units²/Hz × ' + width + ' Hz = ' + total + ' units²', w / 2, h - L);
      }
    },
  });
})();
