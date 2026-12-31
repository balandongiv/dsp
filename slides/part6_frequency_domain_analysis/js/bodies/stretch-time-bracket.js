// composition: A growing sinusoid leaves count badges at successive time boundaries.
(() => {
  'use strict';

  const d = DspKit;
  const record = d.Records.E;
  const rate = record.fs;
  const frequency = record.frequencies[0];
  const oneSecond = record.samples(frequency);
  const wave = t => Math.sin(2 * Math.PI * frequency * t);

  Scene.register('stretch-time-bracket', {
    draw({surface: s, stage, since}) {
      const {ctx, label: l, w, h} = s;
      const frame = {x: 0, y: 0, w, h};
      d.card(s, {x: .25 * l, y: .25 * l, w: w - .5 * l, h: h - .5 * l});
      const end = stage === 1 ? 1 : 2;
      const captured = end - 1 + Math.min(1, since);
      const cursor = end - 1 + d.loop(since, 1.07) / 1.07;
      const left = 2.5 * l;
      const right = w - 1.48 * l;
      const top = 4.15 * l;
      const bottom = h - 3.7 * l;
      const x = t => left + (right - left) * t / 2;
      const y = value => top + (1 - value) * (bottom - top) / 2;
      const label = (value, px, py) => d.label(s, frame, value, px, py);

      label('Reading (units)', w / 2, 1.12 * l);
      for (const value of [-1, 0, 1]) {
        const py = y(value);
        label(value === -1 ? '−1' : value, 1.25 * l, py);
        ctx.strokeStyle = value === 0 ? s.ink : s.grid;
        ctx.lineWidth = .055 * l;
        ctx.beginPath();
        ctx.moveTo(left, py);
        ctx.lineTo(right, py);
        ctx.stroke();
      }
      for (let second = 0; second <= 2; second++) {
        label(second, x(second), bottom + 1.15 * l);
      }
      label('Time (s)', w / 2, h - 1.05 * l);

      for (let second = 1; second <= Math.floor(captured); second++) {
        d.plate(s, String(second * rate), x(second), 2.66 * l, {color: 'blue'});
        ctx.strokeStyle = s.steel;
        ctx.lineWidth = .055 * l;
        ctx.setLineDash(d.DASH);
        ctx.beginPath();
        ctx.moveTo(x(second), 3.57 * l);
        ctx.lineTo(x(second), bottom);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const drawTrace = (start, stop, color, width) => {
        const segments = Math.max(1, Math.ceil((stop - start) * frequency * 25));
        ctx.strokeStyle = color;
        ctx.lineWidth = width * l;
        ctx.beginPath();
        ctx.moveTo(x(start), y(wave(start)));
        for (let i = 1; i <= segments; i++) {
          const time = start + (stop - start) * i / segments;
          ctx.lineTo(x(time), y(wave(time)));
        }
        ctx.stroke();
      };
      drawTrace(0, captured, s.steel, .10);
      const head = Math.min(cursor, captured);
      drawTrace(end - 1, head, s.blue, .13);

      ctx.fillStyle = s.deep;
      ctx.beginPath();
      for (let i = 0; i < Math.floor(rate * captured + 1e-6); i++) {
        const px = x(i / rate);
        const py = y(oneSecond[i % rate]);
        const r = .063 * l;
        ctx.moveTo(px + r, py);
        ctx.arc(px, py, r, 0, 2 * Math.PI);
      }
      ctx.fill();
      ctx.fillStyle = s.orange;
      ctx.beginPath();
      ctx.arc(x(head), y(wave(head)), .14 * l, 0, 2 * Math.PI);
      ctx.fill();
    },
  });
})();
