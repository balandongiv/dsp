// composition: Three response lanes shade beyond the first null, then pin their tallest remaining peaks.
(() => {
  'use strict';
  const d = DspKit;
  const {line, dot, text, responses} = G5;
  const bins = 12;
  const floor = -65;
  const data = responses(bins, 64).map(row => ({
    ...row,
    levels: row.amplitudes.map(v => Math.max(floor, 20 * Math.log10(v))),
  }));

  Scene.register('outer-lobes', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const box = {x: 0.32 * l, y: 0.32 * l, w: s.w - 0.64 * l, h: s.h - 0.64 * l};
      d.card(s, box);
      const left = 7.65 * l;
      const right = s.w - 5.25 * l;
      const X = f => left + (right - left) * f / bins;
      const top = 2.53 * l;
      const lane = (s.h - top - 3.3 * l) / 3;
      const cursor = (t % 3.17) / 3.17;
      const firstPass = stage === 1 && since < 2.1;
      const reveal = firstPass ? d.ramp(since, 0, 2.1) : 1;
      const levelTravel = d.ramp(since, 0.1, 1.9);
      const peakTravel = d.ramp(since, 2, 0.7);
      const shades = [s.blue, s.teal, s.purple];
      const patterns = [[], d.DASH, d.DOT_DASH];

      text(s, 'Relative level (dB)', s.w / 2, 0.99 * l);
      if (stage === 2) text(s, 'Highest side lobe', s.w / 2, 2.12 * l);
      const tickY = top + 3 * lane + 0.48 * l;
      for (const f of [0, 3, 6, 9, 12]) text(s, f, X(f), tickY);
      text(s, 'Offset (bins)', (left + right) / 2, s.h - 1.02 * l);

      data.forEach(({name, levels, zero, peak}, i) => {
        const y = top + i * lane + 0.36 * l;
        const bottom = y + lane - 0.63 * l;
        const Y = level => y + level / floor * (bottom - y);
        const pixel = k => X(bins * k / (levels.length - 1));
        const points = levels.map((level, k) => [pixel(k), Y(level)]);
        const end = Math.floor(reveal * (levels.length - 1));
        const firstNull = pixel(zero);
        const color = shades[i];
        const title = name === 'rect' ? 'Rectangular' : name[0].toUpperCase() + name.slice(1);
        d.label(s, box, title, l, (y + bottom) / 2, {color, align: 'left'});
        s.ctx.fillStyle = s.pale;
        s.ctx.fillRect(firstNull, y, Math.max(0, pixel(end) - firstNull), bottom - y);
        line(s, [[left, bottom], [right, bottom]], s.steel, 0.06);
        line(s, points, s.edge, 0.1);
        line(s, points.slice(0, end + 1), color, 0.11, patterns[i]);

        if (stage === 2) {
          const guideY = Y(levels[peak] * levelTravel);
          const markerX = firstNull + (pixel(peak) - firstNull) * peakTravel;
          line(s, [[firstNull, guideY], [right, guideY]], s.steel, 0.065, d.DASH);
          dot(s, markerX, guideY, s.orange);
          if (peakTravel === 1) {
            const value = String(Math.round(levels[peak])).replace('-', '−') + ' dB';
            d.plate(s, value, right + 2.62 * l, guideY, {color: shades[i]});
          }
        }
        const scan = firstPass ? end : Math.floor(cursor * (levels.length - 1));
        dot(s, ...points[scan], stage === 1 ? s.orange : color, 0.14, stage === 2);
      });
    },
  });
})();
