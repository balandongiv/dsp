// composition: Height copies swing into squares and fold toward the frequency ruler.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('read-power-spectrum', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const {x, y} = plot('Power (units²)', 2, 2.6 * L, h - 5 * L);
      const side = Math.min((y(0) - y(2)) / 2, (x(8) - x(3)) * .28);
      const fold = stage === 2 ? ramp(0, .8) : 0;
      const drop = stage === 2 ? ramp(.8, 1) : 0;
      const swing = stage === 1 ? ramp() : 1;
      for (const {f, a, color} of peaks) {
        const power = a * a / 2;
        const u = x(f);
        const v = y(0);
        const size = a * side;
        const angle = swing * Math.PI / 2;
        const c = s.ctx;
        if (drop < 1) {
          const width = size * Math.sin(angle) * (1 - drop);
          const height = size * (1 - fold / 2) * (1 - drop);
          c.save();
          c.globalAlpha = .25;
          c.fillStyle = color;
          c.fillRect(u, v - height, width, height);
          c.restore();
          line(u, v, u + width, v - size * Math.cos(angle), color, .12);
          line(u + width, v, u + width, v - height, color, .08);
          line(u, v - height, u + width, v - height, color, .08);
          if (fold < 1) {
            const crease = v - size / 2;
            line(u, crease, u + width, crease, color, .06, d.DASH);
          }
        }
        const top = y(mix(a, power, drop));
        line(u, v, u, top, color, .2);
        dot(u, top, color);
        dot(u, mix(top, v, (1 - Math.cos(t * 2)) / 2), s.card, .065);
        if (drop === 1) tag(power, u + (a === 2 ? 1.6 : -2) * L, top, color);
      }
      if (drop === 1) {
        const values = peaks.map(({a}) => a * a / 2);
        tag(values.join(' + ') + ' = ' + (values[0] + values[1]) + ' units²', w / 2, h - L);
      }
    },
  });
})();
