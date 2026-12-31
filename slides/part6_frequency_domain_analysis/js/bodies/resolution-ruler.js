// composition: Three stacked rulers share an origin while the lower interval contracts.
(() => {
  'use strict';

  const d = DspKit;
  const short = d.Records.E.seconds;
  const long = 4 * short;

  Scene.register('resolution-ruler', {
    draw({surface: s, stage, since}, t) {
      const {ctx, label: l, w, h} = s;
      const frame = {x: 0, y: 0, w, h};
      const left = .9 * l;
      const right = w - 5.2 * l;
      const gutter = w - 2.1 * l;
      const lane = h / 3;
      const x = value => left + (right - left) * value / long;
      const label = (value, px, py, color) => d.label(s, frame, value, px, py, {color});
      const length = stage === 1 ? short + (long - short) * d.ramp(since, 0, 2) : long;
      const transfer = stage >= 2 ? d.ramp(since, 0, 1.1) : 0;
      const subdivision = stage >= 2 ? d.ramp(since, 1.1, .8) : 0;
      const spacing = 1 / (short + (long - short) * subdivision);

      const ruler = (row, step, span, unit) => {
        const base = lane * row + .64 * lane;
        const bracket = base - .57 * l;
        d.bracket(s, frame, left, x(span), bracket);
        ctx.strokeStyle = s.deep;
        ctx.lineWidth = .095 * l;
        ctx.beginPath();
        ctx.moveTo(left, base);
        ctx.lineTo(right, base);
        ctx.stroke();
        ctx.strokeStyle = s.line;
        ctx.lineWidth = .055 * l;
        ctx.beginPath();
        for (let i = 0; i * step <= long + 1e-6; i++) {
          const value = i * step;
          const height = Math.abs(value - Math.round(value)) < 1e-6 ? .3 : .17;
          ctx.moveTo(x(value), base);
          ctx.lineTo(x(value), base - height * l);
        }
        ctx.stroke();
        for (let i = 0; i <= long; i++) label(i, x(i), base + .92 * l);
        label(unit, right + 1.15 * l, base + .92 * l);
        return bracket;
      };

      label('Record length', (left + right) / 2, 1.08 * l);
      label(Number(length.toFixed(1)) + ' s', gutter, 1.08 * l, 'blue');
      const track = ruler(0, short, length, 's');
      label('Bin spacing', (left + right) / 2, lane + 1.08 * l);
      label(1 / short + ' Hz', w - 4.65 * l, lane + 1.08 * l, 'blue');
      ruler(1, 1 / short, 1 / short, 'Hz');

      if (stage >= 2) {
        ruler(2, spacing, spacing, 'Hz');
        const equationY = 2 * lane + 1.08 * l;
        if (transfer < 1) {
          const copyY = 1.08 * l + (equationY - 1.08 * l) * transfer;
          if (copyY > 2.6 * l) label(long + ' s', gutter, copyY, 'blue');
        } else {
          label('1 ÷', w - 4.55 * l, equationY);
          label(long + ' s', gutter, equationY, 'blue');
          if (subdivision === 1) label(1 / long + ' Hz', (left + right) / 2, equationY, 'blue');
        }
      }

      if (stage === 1 || transfer === 1) {
        const phase = d.loop(t, 2.9) / 2.9;
        const span = stage === 1 ? length : spacing;
        const y = stage === 1 ? track : 2 * lane + .64 * lane - .57 * l;
        ctx.fillStyle = s.orange;
        ctx.beginPath();
        ctx.arc(x(span * phase), y - .03 * l, .12 * l, 0, 2 * Math.PI);
        ctx.fill();
      }
    },
  });
})();
