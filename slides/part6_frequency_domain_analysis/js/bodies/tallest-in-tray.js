Scene.register('tallest-in-tray', (() => {
  const motion = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)');
  const frame = { travel: 337, startLeft: 295, top: 391, lineLeft: 789, lineRight: 1040 };
  const clock = { x: 520, y: 412 };
  const brick = { x: 960, y: 473 };
  const cranePivot = { x: 1668, y: 704 };
  const clamp = value => Math.max(0, Math.min(1, value));
  const smooth = value => {
    const f = clamp(value);
    return f * f * (3 - 2 * f);
  };
  const lerp = (a, b, f) => a + (b - a) * f;
  const fixed = number => number.toFixed(2);
  const point = (x, y) => fixed(x) + ' ' + fixed(y);

  let parts;
  let step = 1;
  let previousStep = 0;

  function drawRig(offset, lift) {
    const left = frame.lineLeft + offset;
    const right = frame.lineRight + offset;
    const eyeY = frame.top + lift - 10;
    // The frame remains upright under two equal legs of the sling.
    const hookX = (left + right) / 2;
    const hookY = eyeY - 24;
    const dx = hookX - cranePivot.x;
    const dy = hookY - cranePivot.y;
    const reach = Math.hypot(dx, dy);

    parts.frame.setAttribute('transform', 'translate(' + point(offset, lift) + ')');
    // Build the telescoping sections at constant thickness along the boom axis.
    const section = (fraction, across) => point(
      cranePivot.x + fraction * dx - across * dy / reach,
      cranePivot.y + fraction * dy + across * dx / reach
    );
    parts.boom.setAttribute('d', 'M' + section(0, -13) + ' L' + section(0.61, -11) +
      ' L' + section(0.61, 11) + ' L' + section(0, 13) + 'Z');
    parts.extension.setAttribute('d', 'M' + section(0.58, -7) + ' L' + section(1, -7) +
      ' L' + section(1, 7) + ' L' + section(0.58, 7) + 'Z');
    parts.rib.setAttribute('d', 'M' + section(0.08, 0) + ' L' + section(0.55, 0) +
      ' M' + section(0.66, 0) + ' L' + section(0.94, 0));
    parts.hook.setAttribute('cx', fixed(hookX));
    parts.hook.setAttribute('cy', fixed(hookY));
    parts.cables.setAttribute('d', 'M' + point(left, eyeY) + ' L' + point(hookX, hookY) +
      ' L' + point(right, eyeY));
    // The hydraulic ram ends on the moving boom, not on the load.
    const jointX = lerp(cranePivot.x, hookX, 0.32);
    const jointY = lerp(cranePivot.y, hookY, 0.32);
    parts.ram.setAttribute('d', 'M1695 731 L' + point(jointX, jointY));
  }

  function drawPointer(age, t) {
    // The blue tower remains eligible until the inside edge has crossed its footprint.
    const clear = 613 - frame.startLeft;
    const crossedAt = clear / frame.travel;
    let handoff = step >= 2 ? smooth((age - crossedAt) / 0.57) : 0;
    if (step === 1 && previousStep === 2) {
      // Leave the flag on orange until blue has returned to the eligible range.
      handoff = 1 - smooth((age - (1 - crossedAt)) / 0.57);
    }
    const rising = step === 1 && previousStep === 0 ? smooth((age - 0.16) / 0.72) : 1;
    const x = lerp(clock.x, brick.x, handoff);
    const arc = Math.sin(Math.PI * handoff);
    const y = lerp(clock.y, brick.y, handoff) - 58 * arc + 25 * (1 - rising);
    parts.pointer.setAttribute('transform', 'translate(' + point(x, y) + ')');
    parts.pointer.setAttribute('opacity', fixed(rising));
    // The flag is attached down its hoist; just the free end bends in the breeze.
    const flutter = 6 * Math.sin(t * 6.1) + 2 * Math.sin(t * 12.2 + 0.4);
    parts.flag.setAttribute('d', 'M0 -52 Q19 ' + fixed(-59 + 0.4 * flutter) +
      ' 42 ' + fixed(-47 + flutter) + ' Q20 ' + fixed(-46 + 0.55 * flutter) + ' 0 -30Z');
  }

  function drawTram(t) {
    const speed = 112;
    const route = 2530;
    const distance = (speed * t + 825) % route;
    const x = distance - 350;
    const angle = distance * 180 / (Math.PI * 10);
    parts.tram.setAttribute('transform', 'translate(' + point(x, 0) + ')');
    parts.tramWheels.forEach((wheel, index) => {
      const axle = index === 0 ? 72 : 230;
      wheel.setAttribute('transform', 'rotate(' + fixed(angle) + ' ' + axle + ' 831)');
    });

    // A small motion in the trees gives the flag the same visible breeze.
    parts.crowns.forEach((crown, index) => {
      const wind = 3.1 * Math.sin(2.1 * t - index * 0.7);
      crown.setAttribute('transform', 'rotate(' + fixed(wind) + ' 0 -34)');
    });
  }

  return {
    setup(api) {
      const find = suffix => api.slide.querySelector('#tallest-in-tray-' + suffix);
      parts = {
        frame: find('search-frame'),
        boom: find('boom-outline'),
        extension: find('boom-extension'),
        rib: find('boom-rib'),
        hook: find('pulley'),
        cables: find('crane-cables'),
        ram: find('hydraulic'),
        pointer: find('pointer'),
        flag: find('flag'),
        tram: find('tram'),
        tramWheels: [find('tram-rear'), find('tram-front')],
        crowns: Array.from({ length: 4 }, (_, index) => find('crown-' + index)),
      };
      step = 1;
      previousStep = 0;
    },

    step(next) {
      if (next === step) return;
      previousStep = step;
      step = next;
    },

    draw(api, t) {
      if (!parts) return;
      const age = motion?.matches ? 20 : Math.max(0, t - (api.stepStarted ?? 0));
      // Arrival, forward refinement, and return all resolve to the same retained endpoints.
      let offset = step >= 2 ? frame.travel * clamp(age) : 0;
      if (step === 1 && previousStep === 2) {
        offset = frame.travel * (1 - clamp(age));
      }
      const lift = step === 1 && previousStep === 0 ? -19 * (1 - smooth(age / 0.68)) : 0;
      drawRig(offset, lift);
      drawPointer(age, t);
      drawTram(t);
    },

    dispose() {
      parts = null;
    },
  };
})());
