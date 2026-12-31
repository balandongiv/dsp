Scene.register('why-wind-speed-change', (() => {
  let parts, step, previous, samples, marks;
  // Use the slide clock for continuous mechanical motion. Step time controls
  // only the new demonstration. Direct entry and backwards navigation use
  // the same geometry as a completed earlier step.
  function place(id, x, y, rotation) {
    const translation = 'translate(' + x + ' ' + y + ')';
    set(id, 'transform', translation + ' rotate(' + rotation + ')');
  }
  function ease(fraction) {
    const u = clamp(fraction);
    return u * u * (3 - 2 * u);
  }
  function scaleFrom(id, x, y, width, height) {
    const origin = 'translate(' + x + ' ' + y + ')';
    const scale = 'scale(' + width + ' ' + height + ')';
    const back = 'translate(' + (-x) + ' ' + (-y) + ')';
    set(id, 'transform', origin + ' ' + scale + ' ' + back);
  }
  const clamp = x => Math.min(1, Math.max(0, x));
  const set = (id, key, value) => parts[id].setAttribute(key, value);
  const move = (id, x, y) => set(id, 'transform', 'translate(' + x + ' ' + y + ')');
  const show = (id, value) => set(id, 'opacity', value);
  const rotate = (id, angle, x, y) => set(id, 'transform', 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  return {
    setup(api) {
      parts = {};
      for (const id of 'cloud0 cloud1 blades stripe big small disc trace ticks pointer scan caption tag bin0 bin1 bin2 bin3 bin4 bin5 bin6'.split(' ')) {
        parts[id] = api.slide.querySelector('#why-wind-speed-change-' + id);
      }
      step = 0;
      previous = 0;
      for (const [id, element] of Object.entries(parts)) {
        if (!element) throw new Error('Missing scene part ' + id);
      }

      // The integral of the accelerating rotation gives a quadratic phase.
      // Each full turn leaves a mark. Invert the same phase to locate
      // these marks so that they coincide with rising zero crossings.
      samples = [];
      marks = [];
      for (let i = 0; i <= 360; i++) {
        const u = i / 360;
        const y = 780 - 34 * Math.sin(6 * Math.PI * (u + u * u));
        samples.push((i ? 'L' : 'M') + (766 + 996 * u) + ' ' + y);
      }
      for (let i = 0; i <= 6; i++) {
        const x = 766 + 996 * (Math.sqrt(1 + 4 * i / 3) - 1) / 2;
        marks.push({x, path: 'M' + x + ' 819v15'});
      }

    },
    step(n) {
      if (n === step) return;
      previous = step || n;
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const progress = (n, duration) => step < n ? 0 : previous >= n || step > n ? 1 : clamp(elapsed / duration);

      // Continue at the terminal angular velocity after the recorded interval.
      // The cloud drift is tied to the accumulated rotation so that it also
      // accelerates, while the shaft stripe travels around the visible face.
      const turns = t + Math.min(t, 3) ** 2 / 3 + 2 * Math.max(0, t - 3);
      const angle = turns * 360;
      set('blades', 'transform', 'translate(1060 454) rotate(' + angle + ')');
      set('big', 'transform', 'translate(1410 454) rotate(' + angle + ')');
      set('small', 'transform', 'translate(1496 506) rotate(' + (180 - angle * 24 / 14) + ')');
      rotate('disc', -angle * 24 / 14, 1560, 506);
      move('stripe', 0, 21 * Math.sin(turns * Math.PI * 2));
      for (let i = 0; i < 2; i++) {
        move('cloud' + i, 950 + (turns * 49 + i * 470) % 870, 251);
      }
      // The tape has a fixed time scale. Reveal the sampled path without
      // compressing earlier cycles as the pen advances.
      const fraction = step > 1 ? 1 : clamp(t / 3);
      const x = 766 + 996 * fraction;
      const end = Math.floor(fraction * 360);
      const recorded = samples.slice(0, end + 1);
      const penY = 780 - 34 * Math.sin(2 * Math.PI * turns);
      if (fraction < 1) recorded.push('L' + x + ' ' + penY);
      parts.trace.firstElementChild.setAttribute('d', recorded.join(' '));
      parts.ticks.firstElementChild.setAttribute('d', marks.filter(m => m.x <= x).map(m => m.path).join(' '));
      // Return the pointer along the completed tape before the second pass.
      const position = step === 3 ? 1 - ease(elapsed / .45) + ease((elapsed - .45) / 3) : fraction;
      move('pointer', 766 + 996 * position, 0);
      const localTurns = 3 * (position + position ** 2);
      parts.pointer.lastElementChild.setAttribute('cy', 780 - 34 * Math.sin(2 * Math.PI * localTurns));
      show('pointer', step === 3 ? 1 : t < 3 ? 1 : .65);
      // Rise from left to right during the scan. Retain the centre peak and
      // broaden the shoulders when the pointer follows the shrinking intervals.
      const pass = progress(2, 2);
      const spread = ease((elapsed - .45) / 3) * (step === 3 ? 1 : 0);
      show('caption', pass);
      show('scan', step > 1 ? 1 : 0);
      move('scan', 276 + 270 * pass, 0);
      show('tag', pass);
      move('tag', -20 * (1 - pass), 0);
      for (let i = 0; i < 7; i++) {
        const distance = Math.abs(i - 3);
        const rise = clamp(pass * 7 - i);
        const height = distance === 0 ? 1 - pass * .25 : rise * (.8 - distance * .23 + spread * .12);
        set('bin' + i, 'transform', 'translate(0 815) scale(1 ' + height + ') translate(0 -815)');
        show('bin' + i, height > 0 ? 1 : 0);
      }

    },
    dispose() {
      parts = null;
    }
  };
})());
