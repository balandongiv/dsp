// composition: A turning shaft measures three successive spans beneath harmonic stems.
(() => {
  'use strict';
  const d = DspKit;
  const motorSpectrum = d.amplitude(d.Records.K.samples, d.Records.K.fs);
  Scene.register('motor-line-sizes', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const motor = d.Records.K;
      const speed = motor.rpm / 60;
      const spectrum = motorSpectrum;
      const {x, y} = plot('Amplitude (units)', 1, h * .2, h - 6.5 * L, 80, [0, 25, 50, 75]);
      const size = 2.6 * L;
      d.shaft(s, {x: w * .25 - size / 2, y: h - 3 * L, w: size, h: size}, t * 2 * Math.PI);
      tag(speed + ' Hz', w * .44, h - 1.65 * L);
      tag('Slowed playback', w * .76, h - 1.65 * L);
      for (let i = 1; i <= 3; i++) {
        const f = speed * i;
        const a = +spectrum.values[f * motor.seconds].toFixed(2);
        const p = stage === 1 ? ramp(i - 1, .9) : 1;
        const color = [s.blue, s.orange, s.purple][i - 1];
        span(x(f - speed), x(f - speed + speed * p), y(0) - L * .4);
        line(x(f), y(0), x(f), y(a * p), color, .2);
        dot(x(f), y(a * p), color);
        tag(i + '×', x(f) - L * 1.4, y(a), color);
        if (stage === 2) {
          const v = mix(y(0), y(a), ramp((i - 1) * .35, .8));
          line(x(f), v, x(f) + L, v, color, .06, d.DASH);
          tag(a, x(f) + 1.4 * L, v, color);
        }
      }
    },
  });
})();
