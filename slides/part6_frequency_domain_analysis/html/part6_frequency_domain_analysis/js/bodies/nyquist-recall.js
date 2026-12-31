// composition: A spinning wheel feeds a rolling trace above a shaded frequency scale.
(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;

  Scene.register('nyquist-recall', {
    draw({surface: s, stage, since, values}, t) {
      const {ctx, w, h, l, x, y, width, text, line, dot, ruler} = G41Frame(s);
      const edge = fs / 2;
      const slow = d.Records.E.frequencies[0];
      const age = stage === 1 ? 0 : stage === 2 ? Math.min(3, since) : 3;
      const rate = slow + (edge - slow) * age / 3;
      const clock = fs / 23;
      const elapsed = stage === 2 ? since : 0;
      const turns = stage === 1 ? slow * t : stage === 2
        ? slow * t + (edge - slow) * (elapsed * age / 3 - age ** 2 / 6)
        : edge * t;
      const phase = 2 * Math.PI * turns / 23;
      const cy = y(.24);
      const radius = Math.min(width * .12, y(.16));
      const start = x(.31);
      const length = x(1) - start;
      const span = 16;
      const height = n => {
        const delay = n / clock;
        const past = Math.max(0, elapsed - delay);
        const acceleration = (edge - slow) / 3;
        const rampTime = Math.min(3, past);
        const steady = Math.min(delay, elapsed - age);
        const change = acceleration * (age ** 2 - rampTime ** 2) / 2;
        const cycles = stage === 2 ? (slow * delay + change + (edge - slow) * steady) / 23 : rate * delay / 23;
        return cy - radius * Math.cos(phase - 2 * Math.PI * cycles);
      };
      d.shaft(s, {x: x(.13) - radius, y: cy - radius, w: 2 * radius, h: 2 * radius}, phase);
      const px = x(.13) + radius * Math.sin(phase);
      line([[px, height(0)], [x(1), height(0)]], s.grey, .045, d.DASH);
      dot(px, height(0), .16 * l, s.orange);
      const wave = [];
      for (let i = 0; i <= 320; i++) {
        wave.push([x(1) - length * i / 320, height(span * i / 320)]);
      }
      line(wave, s.blue, .11);
      for (let i = 0; i < span; i++) {
        const n = i + d.loop(t * clock, 1);
        dot(x(1) - length * n / span, height(n), .13 * l, s.deep);
      }
      const p = stage === 1 ? 0 : stage === 2 ? d.ramp(since, 0, 1) : 1;
      text(fs, x(.1 + .18 * p), y(.51), 'blue');
      if (p > .65) text('÷ 2', x(.47), y(.51));
      if (p === 1) text('= ' + edge + ' Hz', x(.72), y(.51));
      ctx.fillStyle = s.pale;
      ctx.fillRect(x(0), y(.66), width / 2, y(.12));
      ruler(y(.78), 1, fs, [0, 25, 50, 75, 100]);
      const marker = x(rate / fs);
      line([[marker, y(.67)], [marker, y(.78)]], s.orange, .13);
      dot(marker, y(.67), .15 * l, s.orange);
      text('Range edge', x(.5), y(.615));
      text('Frequency (Hz)', w / 2, y(.93));
    },
  });
})();

