// composition: A finned motor feeds a tall harmonic spectrum and a fixed conversion tray.
(() => {
  'use strict';
  const {d, rate, heights, text, line, dot, stem} = G61;
  const secondsPerMinute = 60;
  const rpm = (rate * secondsPerMinute).toLocaleString('en-US');
  const cosine = turns => Math.cos(2 * Math.PI * turns);

  function recorder(s, {x, y, w, radius: r, height}, turns, signal) {
    const block = (dx, dy, width, high, fill) => {
      d.card(s, {x: x + dx * r, y: y + dy * r, w: width * r, h: high * r},
        {fill, line: 'line', radius: 0.13});
    };
    block(0.22, 0.62, 0.5, 0.27, 'deep');
    block(1.46, 0.62, 0.5, 0.27, 'deep');
    block(0.08, 0.81, 2.21, 0.19, 'deep');
    block(0.1, -0.69, 2.21, 1.43, 'pale');
    block(0.67, -0.99, 0.79, 0.3, 'card');
    for (const offset of [-0.43, -0.21, 0, 0.21, 0.43]) {
      line(s, [[x + 0.26 * r, y + offset * r], [x + 1.48 * r, y + offset * r]], s.line, 0.07);
    }

    const cx = x + 2.11 * r;
    const coupling = 0.83 * r;
    d.shaft(s, {x: cx - coupling, y: y - coupling, w: 2 * coupling, h: 2 * coupling},
      Math.PI + 2 * Math.PI * turns);
    const left = x + 3.65 * r;
    const right = x + w;
    const points = Array.from({length: 101}, (_, i) => {
      const p = i / 100;
      return [left + (right - left) * p, y + height * signal(turns - p)];
    });
    line(s, [[left, y], [right, y]], s.grid, 0.06);
    line(s, points, s.blue, 0.14);

    const angle = Math.PI / 2 + 2 * Math.PI * turns;
    const keyX = cx + 0.29 * r * Math.cos(angle);
    const keyY = y + 0.29 * r * Math.sin(angle);
    line(s, [[keyX, keyY], [x + 3.1 * r, keyY], points[0]], s.steel, 0.07, d.DASH);
    dot(s, ...points[0], s.blue, 0.19);
  }

  Scene.register('read-shaft-rpm', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const chartY = s.h * 0.32;
      const box = {x: 0.5 * l, y: chartY, w: s.w - l, h: s.h - chartY - 1.75 * l};
      const y = (box.y + 1.5 * l) / 2;
      const swing = y - 1.45 * l;
      recorder(s, {x: 0.78 * l, y, w: s.w - 1.6 * l, radius: 1.25 * l, height: swing}, t, cosine);
      text(s, 'Slowed playback', s.w * 0.53, 0.96 * l);
      if (stage === 2 && since > 2.35) {
        d.plate(s, rpm + ' rpm', 3.5 * l, 0.96 * l, {color: s.deep});
      }

      d.card(s, box);
      text(s, 'Amplitude (units)', s.w / 2, box.y + 0.77 * l);
      const left = box.x + 2.6 * l;
      const right = box.x + box.w - 1.1 * l;
      const high = box.y + 1.78 * l;
      const low = box.y + box.h - 2.36 * l;
      const X = f => left + (right - left) * f / 80;
      const Y = a => low - (low - high) * a;
      line(s, [[left, high], [right, high]], s.grid, 0.07, d.DASH);
      line(s, [[left, high], [left, low], [right, low]], s.steel, 0.07);
      text(s, 1, left - 1.1 * l, high);
      text(s, 0, left - 1.1 * l, low);
      for (const f of [0, rate, 2 * rate, 3 * rate]) text(s, f, X(f), low + 0.88 * l);
      text(s, 'Frequency (Hz)', s.w / 2, low + 1.99 * l);

      const scan = stage === 1 ? d.ramp(since, 0.5, 1.65) : 1;
      const selection = X(rate * scan);
      const half = 0.42 * l;
      s.ctx.fillStyle = s.pale;
      s.ctx.fillRect(selection - half, high, 2 * half, low - high);
      line(s, [
        [selection - half, low], [selection - half, high],
        [selection + half, high], [selection + half, low],
      ], s.mid, 0.08, d.DASH);
      const colors = [s.blue, s.orange, s.purple];
      heights.forEach((amplitude, k) => {
        const f = rate * (k + 1);
        const growth = stage === 1 ? d.stagger(since, k, 0.48, 0.64) : 1;
        stem(s, {X, Y}, f, amplitude * growth, colors[k], k);
        if (growth === 1) {
          const bracket = low - 0.37 * l;
          line(s, [[X(f - rate), bracket - 0.18 * l], [X(f - rate), bracket], [X(f), bracket],
            [X(f), bracket - 0.18 * l]], s.steel, 0.06);
        }
      });
      const footer = s.h - 1.04 * l;
      if (stage === 1) {
        text(s, 'Shaft candidate', s.w / 2, footer, s.blue);
        return;
      }
      const x = s.w / 2;
      const arrive = d.ramp(since, 0.05, 0.75);
      const from = X(rate) - 0.6 * l;
      const destination = x - 6.9 * l;
      d.plate(s, rate + ' Hz', from + (destination - from) * arrive, footer, {color: 'blue'});
      if (since >= 0.8) text(s, '× ' + secondsPerMinute + ' s/min', x - 1.54 * l, footer);
      if (since >= 1.35) {
        d.plate(s, '= ' + rpm + ' rpm', x + 5.12 * l, footer, {color: 'deep'});
      }
    },
  });
})();
