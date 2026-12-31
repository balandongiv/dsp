Scene.register('rotate-shelf', (() => {

  let parts, step, previous, started;
  // Each stage has its own local clock. A direct jump completes earlier
  // stages instantly. A repeated step notification leaves its clock alone.
  function phase(stage, elapsed, delay, duration) {
    if (step < stage) return 0;
    if (step > stage) return 1;
    return ease((elapsed - delay) / duration);
  }

  function translate(id, x, y) {
    move(id, 'translate(' + x + ' ' + y + ')');
  }

  function around(id, x, y, angle) {
    move(id, 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  }

  function scale(id, sx, sy) {
    move(id, 'scale(' + sx + ' ' + sy + ')');
  }

  function opacity(id, value) {
    set(id, 'opacity', ramp(value));
  }
  const set = (id, key, value) => parts[id].setAttribute(key, value);
  const move = (id, value) => set(id, 'transform', value);
  const show = (id, yes) => set(id, 'visibility', yes ? 'visible' : 'hidden');
  const ramp = x => Math.min(1, Math.max(0, x));
  const ease = x => ramp(x) ** 2 * (3 - 2 * ramp(x));
  return {
    setup(api) {
      parts = {};
      step = 0;
      previous = 0;
      started = 0;
      for (const el of api.slide.querySelectorAll('[id^="rotate-shelf-"]')) {
        parts[el.id.slice('rotate-shelf-'.length)] = el;
      }
    },
    step(n, api) {
      if (step === n) return;
      previous = step;
      started = api.stepStarted;
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - started);

      // The dial is drawn in local coordinates. Its reference is
      // the upward radius. SVG rotation is clockwise in screen space.
      const centre = { x: 480, y: 550 };
      const length = 205;
      const period = 4;
      const revolution = 360;
      const quarter = revolution / 4;
      const degrees = revolution * t / period;

      // Complete the shared revolution before applying the offset.
      // During the transition hold the solid hand at its top stop.
      // This makes the dashed projection reach the centre at the
      // same instant as the hand reaches the left horizontal radius.
      const cueAngle = revolution * started / period;
      const toTop = (revolution - cueAngle % revolution) % revolution;
      const wait = previous === 1 ? toTop * period / revolution : 0;
      const transitionTime = Math.max(0, elapsed - wait);
      const turn = phase(2, transitionTime, 0, 1);
      const continued = Math.max(0, transitionTime - 1);
      const turnAngle = revolution * continued / period;
      const stop = cueAngle + toTop;
      const atStop = step === 2 && elapsed >= wait;
      const solidAngle = atStop ? stop + turnAngle : degrees;
      const dashedAngle = solidAngle - quarter * turn;

      function point(angle) {
        // Both pointers rotate around the same axle. Their lengths
        // remain constant even as their vertical components change.
        const radians = angle * Math.PI / 180;
        return {
          x: centre.x + length * Math.sin(radians),
          y: centre.y - length * Math.cos(radians)
        };
      }

      function project(kind, angle, visible) {
        const hand = 'pointer' + kind;
        const mark = 'shadow' + kind;
        const ray = 'ray' + kind;
        const beam = 'beam' + kind;
        const tip = point(angle);
        // Set the complete transform each frame to avoid accumulated
        // angular error during repeated revolutions and reverse steps.
        move(hand, 'translate(' + centre.x + ' ' + centre.y +
          ') rotate(' + angle + ')');
        show(ray, visible);
        show(mark, visible);
        if (!visible) return;
        // Horizontal projection transfers only the height of the tip.
        // The right endpoint lies on the ruled strip at a fixed x.
        const start = 'M' + tip.x + ' ' + tip.y;
        const end = 'H942';
        set(beam, 'd', start + end);
        translate(mark, 0, tip.y);
        if (kind === 'dashed') {
          set(beam, 'stroke-dasharray', '12 9');
        }
      }

      // Until the hands diverge there is only a single projection.
      // The dashed outline remains visible on the shared solid hand.
      const separated = turn > 0;
      project('solid', solidAngle, true);
      project('dashed', dashedAngle, separated);
      show('legend2', true);

      // The lamp's rays move with the passing hand. The illumination
      // remains on the dial while the two shadows travel independently.
      const lampAngle = Math.sin(solidAngle * Math.PI / 180);
      around('light', 135, 436, 3 * lampAngle);
      const difference = Math.abs(point(solidAngle).y - point(dashedAngle).y);
      // Both marks must remain legible as their heights cross. The
      // dashed outline moves to the outside edge of the strip only
      // during overlap and returns to the shared scale afterwards.
      if (separated) {
        const clearance = 1 - ease(difference / 32);
        translate('shadowdashed', 18 * clearance, point(dashedAngle).y);
      }

    },
    dispose() {
      parts = null;
    }
  };
})());
