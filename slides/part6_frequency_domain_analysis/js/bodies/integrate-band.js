// composition: A descending bracket bounds the area swept under flat density.
(() => {
  'use strict';

  const d = DspKit;
  const {fs, noiseDensity: density} = d.Records.J;
  const end = fs / 2;
  const width = end * .4;
  const startBand = (end - width) / 2;
  const endBand = (end + width) / 2;
  const heightText = density + ' units²/Hz';
  const widthText = width + ' Hz';
  const powerText = +(density * width).toFixed(5) + ' units²';
  const axes = {
    x: [0, end, [0, startBand, endBand, end], 'Frequency (Hz)'],
    y: [0, density * 2, [0, density, density * 2]],
  };

  Scene.register('integrate-band', {
    draw({surface: s, stage, since}, t) {
      const {ctx, w, h, label: l} = s;
      const box = {x: .55 * l, y: .45 * l, w: w - 1.1 * l, h: h - .9 * l};
      d.card(s, box);
      d.label(s, box, 'PSD (units²/Hz)', w / 2, 1.22 * l);
      const chart = d.axes(s, {x: 1.16 * l, y: 3.24 * l, w: w - 2.26 * l, h: h - 5.14 * l}, axes);
      const {X, Y} = chart;
      const left = X(startBand);
      const right = X(endBand);
      const level = Y(density);
      const base = Y(0);
      const filling = stage >= 2;
      const bound = filling ? 1 : d.ramp(since, 0, 1.35);
      const fill = filling ? d.ramp(since, 0, 2) : 0;
      const bracket = Y(2 * density) + (level - .49 * l - Y(2 * density)) * bound;
      const cycle = d.loop(t, 3.8) / 3.8;
      const front = left + (right - left) * (fill < 1 ? fill : cycle);
      const bottom = level + (base - level) * bound;

      ctx.fillStyle = s.pale;
      ctx.fillRect(left, level, (right - left) * fill, base - level);
      d.curve(s, chart, [{x: 0, y: density}, {x: end, y: density}], {color: 'blue', width: .14 * l});
      d.label(s, box, 'Selected band', (left + right) / 2, 2.55 * l);
      d.bracket(s, box, left, right, bracket);
      ctx.strokeStyle = s.mid;
      ctx.lineWidth = .09 * l;
      ctx.beginPath();
      for (const x of [left, right]) {
        ctx.moveTo(x, level);
        ctx.lineTo(x, bottom);
      }
      ctx.stroke();

      if (!filling) {
        const lift = .22 * l * (1 + Math.sin(t * 2.4));
        ctx.strokeStyle = s.blue;
        ctx.lineWidth = .065 * l;
        ctx.beginPath();
        ctx.moveTo(left, bracket - lift);
        ctx.lineTo(left + (right - left) * cycle, bracket - lift);
        ctx.stroke();
        return;
      }
      ctx.strokeStyle = s.orange;
      ctx.lineWidth = .1 * l;
      ctx.beginPath();
      ctx.moveTo(front, level);
      ctx.lineTo(front, base);
      ctx.stroke();

      if (fill < 1) return;
      const factors = [
        [heightText, 'blue', 2],
        ['×', 'ink', 2.25],
        [widthText, 'mid', 2.25],
        ['=', 'ink', 2.58],
        [powerText, 'blue', 2.58],
      ];
      const gap = .43 * l;
      const totalWidth = factors.reduce((sum, [text]) => sum + ctx.measureText(text).width, 0);
      let position = (w - totalWidth - (factors.length - 1) * gap) / 2;
      for (const [text, color, start] of factors) {
        const appear = d.ramp(since, start, .24);
        const width = ctx.measureText(text).width;
        ctx.save();
        ctx.globalAlpha = appear;
        d.label(s, box, text, position + width / 2, h - 1.22 * l + .22 * l * (1 - appear), {color});
        ctx.restore();
        position += width + gap;
      }
    },
  });
})();
