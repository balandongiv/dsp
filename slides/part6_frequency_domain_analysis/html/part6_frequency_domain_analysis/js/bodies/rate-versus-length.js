// composition: Two independent frequency scales respond above a travelling sample strip.
(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;

  Scene.register('rate-versus-length', {
    controls: [
      {type: 'choice', label: 'Sampling rate', options: ['100', '200'], value: '100'},
      {type: 'choice', label: 'Duration', options: ['1', '4'], value: '1'},
    ],
    step(stage, api) {
      api.manual = false;
      api.setValue('Sampling rate', stage === 2 ? '200' : '100');
      api.setValue('Duration', stage === 3 ? '4' : '1');
    },
    change(api) {
      api.manual = true;
    },
    draw({surface: s, stage, since, values, manual}, t) {
      const {ctx, l, x, y, width, text, line, dot, ruler} = G41Frame(s);
      const rate = Number(values['Sampling rate']);
      const duration = Number(values.Duration);
      const edge = rate / 2;
      const spacing = 1 / duration;
      const count = rate * duration;
      const elapsed = d.loop(t, duration);
      const fraction = duration / 4;
      const range = edge / fs;
      const growth = manual ? 1 : d.ramp(since, 0, .8);
      const start = stage === 1 ? 0 : stage === 2 ? .5 : 1;
      const shade = start + (range - start) * growth;
      text(rate + ' samples/s', x(.25), y(.07), 'blue');
      text(duration + ' s', x(.78), y(.07), 'blue');
      text('Range edge', x(.23), y(.19));
      text(edge + ' Hz', x(.77), y(.19), 'blue');
      const base = y(.32);
      ctx.fillStyle = s.pale;
      ctx.fillRect(x(0), base - .6 * l, width * shade, .6 * l);
      ruler(base, range, edge, edge === fs ? [0, 25, 50, 75, 100] : [0, 25, 50]);
      line([[x(shade), base - .65 * l], [x(shade), base]], s.orange, .1);
      text('Frequency (Hz)', x(.5), y(.44));
      text('Bin spacing', x(.23), y(.55));
      text(spacing + ' Hz', x(.77), y(.55), 'blue');
      const bins = 4 * duration;
      ruler(y(.66), 1, bins, duration === 1 ? [0, 2, 4] : [0]);
      if (duration === 4) {
        text(2, x(.5), y(.66) + .72 * l);
        text(4, x(1), y(.66) + .72 * l);
      }
      d.bracket(s, {x: 0, y: 0, w: s.w, h: s.h}, x(0), x(1 / bins), y(.61));
      const row = y(.81);
      const r = width / (4 * rate) * .4;
      for (let i = 0; i < count; i++) {
        dot(x(i / (4 * rate)), row, r, i < elapsed * rate ? s.blue : s.steel);
      }
      line([[x(0), row + .32 * l], [x(fraction), row + .32 * l]], s.line);
      const head = x(elapsed / 4);
      line([[head, row - .45 * l], [head, row + .4 * l]], s.orange, .11);
      text('Sample count', x(.19), y(.93));
      text(count, x(.46), y(.93), 'blue');
      text('Slowed playback', x(.76), y(.93));
    },
  });
})();

