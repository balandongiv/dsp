// composition: A flat roof drops onto a record and a pair of tips travel together.
(() => {
  const d = DspKit;
  const {line, text, frame, plot, dot} = G5;
  const E = d.Records.E;
  const samples = Array.from(E.samples(E.frequencies[0]));
  const weights = d.weights('rect', samples.length);
  const result = samples.map((v, i) => v * weights[i]);

  Scene.register('rectangular-weight', {
    draw({surface: s, stage, since}) {
      const map = frame(s);
      const u = s.label;
      const h = s.h;
      const X = p => map(0.06 + 0.88 * p);
      const p = d.loop(since, 3) / 3;
      const y = h * 0.38;
      const roof = h * 0.23 - u * 0.55 * (1 - d.ramp(since, 0, 1));
      const zero = (y + h - 3.9 * u) / 2;
      const Y = v => zero - v * (zero - y - 0.65 * u);
      text(s, 'Weight', map(0.25), u, s.blue);
      text(s, 'Cut edges', map(0.75), u);
      line(s, [[map(0), y], [X(0), y], [X(0), roof], [X(1), roof], [X(1), y], [map(1), y]], s.blue);
      for (const edge of [0, 1]) {
        line(s, [[X(edge), y], [X(edge), h - 3.5 * u]], s.steel, 0.06, d.DASH);
        text(s, edge, X(edge), h - 2.7 * u);
      }
      text(s, '1', map(0), roof);
      text(s, '0', map(0), y + 0.6 * u);
      text(s, 'Time (s)', map(0.5), h - 2.7 * u);
      text(s, 'Slowed playback', map(0.5), h - u);
      line(s, [[X(0), zero], [X(1), zero]], s.grey, 0.06);
      line(s, [[X(p), roof], [X(p), h - 3.5 * u]], s.steel, 0.05, d.DASH);
      plot(s, samples, X, Y, 1, s.blue, [], true);
      if (stage === 2) plot(s, result, X, Y, p, s.deep, d.DASH);
      dot(s, X(p), roof, s.orange);
    }
  });
})();
