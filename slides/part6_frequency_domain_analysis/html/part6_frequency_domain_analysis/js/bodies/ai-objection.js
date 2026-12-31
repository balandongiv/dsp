// composition: A rolling audio strip feeds two parallel banks and their persistent feature maps.
'use strict';

partSixOpening('ai-objection', ({s, c, d, t, w, X, Y, stroke, path, circle, box, plate, wave, stage, age}) => {
  const clock = t - (stage >= 3 ? age * 0.6 : 0);
  const shift = stage >= 2 ? d.ramp(age, 0, 1.4) : 0;
  const left = w * 0.04;
  const span = w * 0.92;
  const fork = w * 0.12;
  const bank = w * 0.37;
  const feature = w * 0.59;
  const width = w * 0.37;
  const sound = u => Math.sin(12 * Math.PI * u) + 0.45 * Math.sin(26 * Math.PI * u);
  box(left, 52, span, 86);
  path([[left + 12, 95], [left + span - 12, 95]], s.edge);
  wave(left + 12, 95, span - 24, u => 24 * sound(u - clock / 3), s.ink);
  plate('Schematic', w / 2, 29);
  path([[fork, 138], [fork, 415]], s.deep);
  for (let i = 0; i < 2; i++) {
    const y = 254 + i * 161;
    const color = i ? s.orange : s.blue;
    const change = i * shift;
    plate(i ? 'Learned input' : 'Fixed input', bank, y - 82, i ? 'orange' : 'blue');
    path([[fork, y], [feature, y]], s.deep);
    circle(fork, y, 6, s.mid);
    circle(fork, 138 + (y - 138) * d.loop(clock, 1.5) / 1.5, 7, s.mid);
    const size = w * 0.32;
    const start = bank - size / 2;
    box(start, y - 48, size, 99);
    const bottom = y + 43;
    path([[start + 8, bottom], [start + size - 8, bottom]], s.grey);
    const cols = 20;
    const step = (width - 16) / cols;
    box(feature, y - 54, width, 108);
    const cursor = clock * cols / 3;
    const count = stage === 1 ? Math.min(cols, 1 + Math.floor(cursor)) : cols;
    for (let k = 0; k < 4; k++) {
      const center = 0.18 + k * 0.21 + change * (k % 2 ? 0.035 : -0.025);
      const radius = 0.14 + change * 0.045;
      const peak = start + center * size;
      const half = radius * size;
      path([[peak - half, bottom], [peak, y - 38], [peak + half, bottom]], color, stroke * 2);
      for (let j = 0; j < count; j++) {
        const time = (Math.floor(cursor) - j) / cols;
        const energy = Math.abs(sound(time + center) + sound(time + center + radius / 3)) / 2;
        c.fillStyle = energy > 0.85 ? s.deep : energy > 0.45 ? s.mid : s.pale;
        c.fillRect(X(feature + width - 8 - (j + 1) * step), Y(y - 49 + k * 25), X(step * 0.91), Y(22));
      }
    }
  }
});
