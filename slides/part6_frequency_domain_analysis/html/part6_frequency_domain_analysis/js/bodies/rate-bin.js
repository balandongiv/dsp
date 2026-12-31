// composition: A duration strip feeds a hopping bracket on two aligned rulers.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('rate-bin', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const duration = d.Records.A.seconds;
      const gap = 1 / duration;
      const x = i => 1.6 * L + (w - 3.2 * L) * i / 10;
      const p = stage === 1 ? ramp() : 1;
      span(x(0), mix(x(0), x(10), p), h * .1);
      dot(mix(x(0), x(10), d.loop(t, 3) / 3), h * .1, s.blue);
      const q = stage === 1 ? ramp(1) : 1;
      tag(duration + ' s', mix(w / 2, w * .44, q), mix(h * .1, h * .29, q));
      if (q > .8) {
        tag('1 ÷', w * .29, h * .29);
        tag('= ' + gap + ' Hz', w * .65, h * .29);
      }
      tag('Bin number', w / 2, h * .44);
      tag('Frequency (Hz)', w / 2, h * .91);
      line(x(0), h * .61, x(10), h * .61);
      for (let i = 0; i <= 10; i++) {
        line(x(i), h * .58, x(i), h * .64);
        if (i <= 3 || i === 5 || i === 10) {
          tag(i, x(i), h * .52);
          tag(i * gap, x(i), h * .77);
        }
      }
      const hop = i => stage === 2 ? ramp(i * .5, .35) : 0;
      const n = hop(0) + hop(1) + hop(2);
      for (let i = 0; i < 3; i++) {
        if (hop(i)) span(x(i), x(i + hop(i)), h * .67, s.blue);
      }
      span(x(n), x(n + 1), h * .56, s.orange);
      if (n === 3) dot(x(3), h * .61, s.orange, .22 + .06 * Math.sin(t * 3));
    },
  });
})();
