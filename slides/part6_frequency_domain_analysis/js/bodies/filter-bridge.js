// composition: A sliding frequency window isolates the slow wave beneath a rolling mixture.
'use strict';

partSixOpening('filter-bridge', ({s, d, t, w, stroke, path, circle, box, plate, wave, stage, age}) => {
  const [slow, fast] = d.Records.A.parts;
  const left = w * 0.045;
  const width = w * 0.91;
  const mid = 125;
  const base = 423;
  const line = f => left + width * f / 10;
  const slide = stage === 2 ? d.ramp(age, 0, 1.2) : 0;
  const fade = stage === 2 ? d.ramp(age, 0.85, 1.3) : 0;
  const growth = stage === 1 ? d.ramp(age, 0, 1.4) : 1;
  const pulse = 1 + 0.035 * Math.sin(2 * Math.PI * t / 3);
  const time = u => u + t / 5;
  box(left - 8, 22, width + 16, 206);
  path([[left, mid], [left + width, mid]], s.grey);
  if (fade > 0) {
    wave(left, mid, width, u => -31 * (slow(time(u)) + fast(time(u))), s.edge);
  }
  wave(left, mid, width, u => -31 * (slow(time(u)) + (1 - fade) * fast(time(u))), s.ink);
  path([[left, base], [left + width, base]], s.deep, stroke * 1.5);
  for (const [i, f] of [3, 8].entries()) {
    const x = line(f);
    const top = base - (2 - i) * 55 * growth * pulse;
    const color = i ? s.orange : s.blue;
    if (i && fade > 0) {
      path([[x, base], [x, top]], s.edge, stroke * 3);
      circle(x, top, 8, s.pale, s.edge);
    }
    const end = i ? top + fade * (base - top) : top;
    if (end < base) {
      path([[x, base], [x, end]], color, stroke * 3);
      circle(x, end, 8, color, color);
    }
    plate(f + ' Hz', x, 468);
  }
  plate('Other components', line(7.55), 265, 'orange');
  if (stage === 2) {
    const x = line(1 + 2 * slide);
    const size = width * 0.09;
    path([[x - size, 322], [x - size, 299], [x + size, 299], [x + size, 322]], s.blue, stroke * 2);
    plate('Wanted band', line(3), 265, 'blue');
  }
});
