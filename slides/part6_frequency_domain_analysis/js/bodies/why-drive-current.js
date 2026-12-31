Scene.register('why-drive-current', (() => {
  let parts;
  let step = 1;
  let previous = 0;

  function reveal(n, elapsed) {
    if (step < n) return 0;
    if (!previous || previous >= n || step > n) return 1;
    const x = Math.max(0, Math.min(1, elapsed / 0.85));
    return x * x * (3 - 2 * x);
  }

  return {
    setup(api) {
      parts = {};
      for (const key of ['sum', 'base', 'third', 'pulse', 'meter', 'stripe', 'stripe2',
                         'scan', 'dot1', 'dot2', 'first', 'second', 'tip', 'vector', 'rotor', 'split', 'join', 'reading', 'ratio']) {
        parts[key] = api.slide.querySelector('#why-drive-current-' + key);
      }
      previous = 0;
      step = 1;
    },
    step(n) {
      previous = step === 1 && !parts.sum.hasAttribute('d') ? 0 : step;
      step = n;
    },
    draw(api, t) {
      const elapsed = t - api.stepStarted;
      const split = reveal(2, elapsed);
      const join = reveal(3, elapsed);
      const angle = Math.PI * t;
      const phase = x => (x - 1180) * Math.PI / 150 - t * 2.4;
      const base = x => Math.sin(phase(x));
      const third = x => 0.8 * Math.sin(3 * phase(x));
      const current = x => base(x) + third(x);
      // The wire is a quadratic Bezier. Invert its horizontal coordinate
      // to put each sample on the actual centreline of the conductor.
      function arch(x) {
        const u = 2 * (x - 336) / (928 + Math.sqrt(928 ** 2 + 24 * (x - 336)));
        return 734 * (1 - u) ** 2 + 2 * 659 * u * (1 - u) + 733 * u ** 2;
      }

      // The two traces and the sum use identical sample positions in phase.
      // Traverse a whole number of wavelengths before wrapping the cursor.
      const cursor = 1180 + (t * 112) % 600;
      const sample = cursor - 600;
      const fundamental = 23 * base(cursor);
      const harmonic = 23 * third(cursor);
      const baseline = arch(sample);
      const intermediate = baseline - fundamental;
      const total = intermediate - harmonic;

      parts.scan.setAttribute('transform', 'translate(' + cursor + ' 0)');
      parts.scan.setAttribute('opacity', Math.min(1, (cursor - 1180) / 25, (1780 - cursor) / 25));
      parts.dot1.setAttribute('transform', 'translate(0 ' + (-fundamental) + ')');
      parts.dot2.setAttribute('transform', 'translate(0 ' + (-harmonic) + ')');

      // Stack the signed displacements head to tail. A negative harmonic
      // shortens the fundamental and the tip stays on the machine trace.
      parts.vector.setAttribute('transform', 'translate(' + sample + ' 0)');
      parts.first.setAttribute('d', 'M0 ' + baseline + 'V' + intermediate);
      parts.second.setAttribute('d', 'M0 ' + intermediate + 'V' + total);
      parts.tip.setAttribute('transform', 'translate(0 ' + total + ')');
      parts.vector.setAttribute('opacity', Math.min(1, (cursor - 1180) / 25, (1780 - cursor) / 25));

      function plot(name, start, end, height) {
        let path = '';
        for (let x = start; x <= end; x += 2) {
          path += (x === start ? 'M' : 'L') + x + ' ' + height(x).toFixed(2);
        }
        parts[name].setAttribute('d', path);
      }

      // Keep the displayed percentages independent of the illustrative
      // shape. The two-component model does not estimate total distortion.
      // The third harmonic has triple the angular phase and 80% amplitude.
      // Once the branches open, the projected component curves travel
      // across the whole inset without changing their phase at a step.
      plot('sum', 356, 1260, x => arch(x) - 23 * current(x));
      plot('meter', 156, 258, x => 712 - 10 * current(356 + 5 * (x - 156)));
      plot('base', 1180, 1180 + 2 * Math.round(307 * split), x => 320 - 23 * base(x));
      plot('third', 1180, 1180 + 2 * Math.round(307 * split), x => 452 - 23 * third(x));
      // Introduce the numerical readouts as the branches reach their ends.
      // Their positions settle inside the space reserved under each trace.
      const reading = Math.max(0, Math.min(1, (split - 0.45) / 0.55));
      parts.reading.setAttribute('opacity', reading);
      parts.ratio.setAttribute('opacity', reading);
      parts.split.setAttribute('opacity', split);
      parts.join.setAttribute('opacity', join);
      parts.reading.setAttribute('transform', 'translate(0 ' + (14 * (1 - split)) + ')');
      parts.ratio.setAttribute('transform', 'translate(0 ' + (14 * (1 - split)) + ')');
      // The shaft is viewed from the side, with the end of the pump
      // exposed to show its rotation. Project a mark on each half of
      // the coupling onto the visible half of the rotating cylinder.
      // The diametrically opposite mark emerges as the first rolls away.
      parts.rotor.setAttribute('transform', 'rotate(' + 180 * t + ' 1738 690)');
      for (const [name, offset] of [['stripe', 0], ['stripe2', Math.PI]]) {
        const y = 689 + 32 * Math.sin(angle + offset);
        parts[name].setAttribute('d', 'M1597 ' + y + 'h19M1635 ' + y + 'h19');
        parts[name].setAttribute('opacity', Math.max(0, Math.cos(angle + offset)));
      }
      // A short leading section highlights the current in the phase wire.
      // It fades at each gland so that the return to the cabinet is hidden.
      const x = 356 + (t * 144) % 880;
      const start = Math.round(x);
      plot('pulse', start, start + 24, u => arch(u) - 23 * current(u));
      parts.pulse.setAttribute('opacity', Math.min(1, (x - 356) / 40, (1236 - x) / 40));
    },
    dispose() {
      parts = null;
    }
  };
})());
