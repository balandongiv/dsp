// composition: A fixed orange reference tests two spectra as the window changes.
(() => {
  const d = DspKit;
  const {line, text, frame, plot, dot} = G5;
  const F = d.Records.F;
  const label = 'Window';
  const options = ['Rectangular', 'Hann', 'Hamming'];
  const frequencies = Array.from({length: 301}, (_, i) => 13 + i / 50);
  const db = value => Math.max(-70, 20 * Math.log10(value));
  const weak = db(d.dense(F.weak, F.fs, [16])[0]);
  const spectra = F.windows.map(window => [F.strong, F.samples].map(samples =>
    Array.from(d.dense(samples, F.fs, frequencies, window), db)));

  Scene.register('weak-sixteen', {
    controls: [{type: 'choice', label, options, value: options[0]}],
    step(stage, api) {
      api.manual = false;
      api.setValue(label, options[stage - 1]);
    },
    change(api) {
      api.manual = true;
    },
    draw(api) {
      const {surface: s, stage, since} = api;
      const map = frame(s);
      const u = s.label;
      const top = 3.4 * u;
      const base = s.h - 3.3 * u;
      const X = f => map(0.12 + 0.88 * f);
      const Y = v => base - (v + 70) / 55 * (base - top);
      const index = stage === 2 && !api.manual && since >= 2 ? 2 : options.indexOf(api.values[label]);
      if (api.values[label] !== options[index]) api.setValue(label, options[index]);
      const p = d.loop(since, 2) / 2;
      text(s, 'Amplitude (dB re 1)', map(0.5), u);
      text(s, 'Strong only', map(0.25), 2.35 * u, s.blue);
      text(s, 'Both tones', map(0.75), 2.35 * u);
      text(s, 'Frequency (Hz)', map(0.5), s.h - u);
      for (const v of [-70, -45, -15]) {
        text(s, v, map(0.03), Y(v));
        line(s, [[X(0), Y(v)], [X(1), Y(v)]], s.grid, 0.05);
      }
      for (const f of [13, 16, 19]) text(s, f, X((f - 13) / 6), s.h - 2.35 * u);
      line(s, [[X(p), top], [X(p), base]], s.grey, 0.05, d.DASH);
      plot(s, spectra[index][1], X, Y, p, s.ink);
      plot(s, spectra[index][0], X, Y, p, s.blue, d.DASH);
      line(s, [[X(0.45), Y(weak)], [X(0.55), Y(weak)]], s.orange);
      dot(s, X(0.5), Y(weak), s.orange);
    }
  });
})();
