// composition: Mirrored peaks unfold around one origin and release three measuring brackets.
(() => {
  const d = DspKit;
  const {line, dot, text, frame, responses} = G5;
  const data = responses(3, 64);

  Scene.register('central-lobe', {
    draw({surface: s, stage, since}) {
      const map = frame(s);
      const u = s.label;
      const X = offset => map((offset + 3) / 6);
      const top = 2.2 * u;
      const base = s.h - 6.1 * u;
      const Y = v => base - (base - top) * v;
      const p = d.loop(since, 2) / 2;
      const move = stage === 2 ? d.ramp(since, 0, 1) : 0;
      const colors = [s.blue, s.teal, s.purple];
      const styles = [[], d.DASH, d.DOT_DASH];
      text(s, 'Relative amplitude', X(0), u);
      text(s, 'Offset (bins)', X(0), s.h - u);
      text(s, 'First zero', X(-1.95), base + 1.85 * u);
      for (const f of [-3, -2, 0, 1, 2, 3]) text(s, f, X(f), s.h - 2.35 * u);
      line(s, [[X(-3), base], [X(3), base]], s.grey, 0.06);
      data.forEach(({amplitudes, zero, name}, i) => {
        const end = zero / 64;
        const color = colors[i];
        const points = amplitudes.map((value, k) => [X(k / 64), Y(value)]);
        const mirror = points.slice(1).reverse().map(([x, y]) => [2 * X(0) - x, y]);
        const curve = mirror.concat(points);
        const centre = mirror.length;
        const length = Math.floor(zero * p);
        line(s, curve, s.edge, 0.07, styles[i]);
        line(s, curve.slice(centre - length, centre + length + 1), color, 0.13, styles[i]);
        const tip = points[length];
        dot(s, ...tip, color, 0.18, i > 0);
        const y = base + (0.5 + i * 0.64 + move * 0.55) * u;
        const right = X(end * (stage === 2 ? 1 : p));
        line(s, [[X(0), y - 0.2 * u], [X(0), y], [right, y], [right, y - 0.2 * u]], color, 0.1, styles[i]);
        if (stage === 2) dot(s, X(end), base, color, 0.14, true);
        const nameText = name === 'rect' ? 'Rectangular' : name[0].toUpperCase() + name.slice(1);
        text(s, nameText, X(-1.95), top + i * 1.25 * u, color);
      });
    }
  });
})();
