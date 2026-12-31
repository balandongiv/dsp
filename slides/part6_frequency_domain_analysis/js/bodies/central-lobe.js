// composition: Overlaid window responses open from centre above three named first-zero spans.
(() => {
  const d = DspKit;
  const {line, dot, responses} = G5;
  const resolution = 64;
  const data = responses(3, resolution);

  Scene.register('central-lobe', {
    draw({surface: s, stage, since}) {
      const l = s.label;
      const margin = 0.55 * l;
      const box = {x: margin, y: margin, w: s.w - 2 * margin, h: s.h - 2 * margin};
      const X = offset => 1.3 * l + (s.w - 2.6 * l) * (offset + 3) / 6;
      const top = 2.65 * l;
      const base = s.h - 7.55 * l;
      const Y = amplitude => base - (base - top) * amplitude;
      const sweep = Math.min(1, since / 2);
      const progress = stage >= 2 ? 1 : sweep;
      const replay = since < 2 ? sweep : d.loop(since, 2) / 2;
      const colors = [s.blue, s.teal, s.purple];
      const styles = [[], d.DASH, d.DOT_DASH];
      d.card(s, box);
      d.label(s, box, 'Relative amplitude', X(0), 1.4 * l);
      d.label(s, box, 'Offset (bins)', X(0), s.h - 1.35 * l);
      line(s, [[X(-3), base], [X(3), base]], s.steel, 0.065);
      for (const f of [-3, -2, 0, 1, 2, 3]) {
        d.label(s, box, String(f).replace('-', '−'), X(f), base + 0.96 * l);
      }
      const row = i => base + (2.8 + i * 1.25) * l;
      d.label(s, box, 'First zero', s.w - 1.05 * l, row(0) - 0.12 * l, {align: 'right'});

      data.forEach(({amplitudes, zero, name}, i) => {
        const color = colors[i];
        const central = Math.floor(zero * progress);
        const points = Array.from({length: 2 * amplitudes.length - 1}, (_, k) => {
          const offset = k - amplitudes.length + 1;
          return [X(offset / resolution), Y(amplitudes[Math.abs(offset)])];
        });
        const origin = amplitudes.length - 1;
        line(s, points, s.grid, 0.072, styles[i]);
        line(s, points.slice(origin - central, origin + central + 1), color, 0.13, styles[i]);

        const tip = Math.floor(zero * replay);
        if (tip > 0) dot(s, ...points[origin + tip], color, 0.135, i > 0);
        if (progress === 1) dot(s, X(zero / resolution), base, color, 0.12 + i * 0.045, true);
        const y = row(i) - (stage >= 2 ? (1 - d.ramp(since, 0, 0.75)) * 0.42 * l : 0);
        const start = X(0);
        const end = X(central / resolution);
        line(s, [[start, y - 0.28 * l], [start, y], [end, y], [end, y - 0.28 * l]], color, 0.105, styles[i]);
        const title = name === 'rect' ? 'Rectangular' : name[0].toUpperCase() + name.slice(1);
        d.label(s, box, title, start - 0.62 * l, y - 0.14 * l, {color, align: 'right'});
      });
    },
  });
})();
