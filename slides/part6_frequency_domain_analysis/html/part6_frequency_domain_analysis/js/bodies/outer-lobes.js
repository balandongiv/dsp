// composition: Three stacked responses shade their outer regions and catch the tallest side peaks.
(() => {
  const d = DspKit;
  const {line, dot, text, frame, responses} = G5;
  const data = responses(12, 64);

  Scene.register('outer-lobes', {
    draw({surface: s, stage, since}) {
      const map = frame(s);
      const u = s.label;
      const height = (s.h - 6.4 * u) / 3;
      const X = f => map(0.34 + 0.66 * f / 12);
      const p = d.loop(since, 2) / 2;
      const colors = [s.blue, s.teal, s.purple];
      text(s, 'Relative level (dB)', map(0.5), u);
      text(s, 'Offset (bins)', map(0.5), s.h - u);
      if (stage === 2) text(s, 'Highest side lobe', map(0.5), 2.35 * u);
      for (const f of [0, 3, 6, 9, 12]) text(s, f, X(f), s.h - 2.35 * u);
      data.forEach(({amplitudes, zero, peak, name}, i) => {
        const top = 3.35 * u + i * height;
        const base = top + height - 0.5 * u;
        const Y = v => top - Math.max(-65, v) / 65 * (base - top);
        const levels = amplitudes.map(v => 20 * Math.log10(v));
        const color = colors[i];
        const title = name === 'rect' ? 'Rectangular' : name[0].toUpperCase() + name.slice(1);
        text(s, title, map(0.15), top + 0.45 * u, color);
        const end = stage === 1 ? Math.floor(p * (levels.length - 1)) : levels.length - 1;
        const shade = X(zero / 64);
        s.ctx.fillStyle = s.pale;
        s.ctx.fillRect(shade, top, Math.max(0, X(end / 64) - shade), base - top);
        const points = levels.map((v, k) => [X(k / 64), Y(v)]);
        line(s, points, s.edge, 0.07);
        line(s, points.slice(0, end + 1), color, 0.1);
        line(s, [[X(0), base], [X(12), base]], s.grey, 0.05);
        if (stage === 1) {
          dot(s, ...points[end], s.orange);
          return;
        }
        const down = d.ramp(since, 0, 2);
        const across = d.ramp(since, 2, 0.8);
        const y = Y(levels[peak] * down);
        const x = X(peak / 64 * across);
        line(s, [[X(0), y], [X(12), y]], s.steel, 0.06, d.DASH);
        dot(s, x, y, s.orange);
        if (across === 1) text(s, Math.round(levels[peak]) + ' dB', map(0.15), top + 1.75 * u, color);
        if (across === 1) dot(s, X(12 * p), Y(levels[Math.round(p * (levels.length - 1))]), color, 0.15, true);
      });
    }
  });
})();
