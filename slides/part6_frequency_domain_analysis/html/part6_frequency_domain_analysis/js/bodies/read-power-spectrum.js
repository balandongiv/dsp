// composition: Height copies swing into squares and fold toward the frequency ruler.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('read-power-spectrum', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const {x, y} = plot('Power (units²)', 2, h * .16, h - 5 * L);
      const side = Math.min((y(0) - y(2)) / 2, w * .11);
      const fold = stage === 2 ? ramp(0, .8) : 0;
      const drop = stage === 2 ? ramp(.8, 1) : 0;
      const swing = stage === 1 ? ramp() : 1;
      for (const {f, a, color} of peaks) {
        const power = a * a / 2;
        const u = x(f);
        const v = y(0);
        const size = a * side;
        const angle = swing * Math.PI / 2;
        const left = u - size * Math.sin(angle);
        const top = v - size * Math.cos(angle);
        const upper = v - size;
        const c = s.ctx;
        c.save();
        c.globalAlpha = .25 * (1 - drop);
        c.fillStyle = color;
        c.beginPath();
        c.moveTo(u, v);
        c.lineTo(left, top);
        c.lineTo(left, upper);
        c.lineTo(mix(u, left, fold), v - size);
        c.fill();
        c.restore();
        line(u, v, left, top, color, .12);
        line(left, top, left, upper, color);
        line(u, v, u, y(mix(a, power, drop)), color, .18);
        dot(u, y(mix(a, power, drop)), color);
        if (drop > .9) tag(power, u + L, y(power), color);
        dot(mix(left, u, d.loop(t, 3) / 3), v, color, .14);
      }
      if (drop > .9) {
        const values = peaks.map(({a}) => a * a / 2);
        tag(values.join(' + ') + ' = ' + (values[0] + values[1]) + ' units²', w / 2, h - L);
      }
    },
  });
})();
