Scene.register('lamp-spill', (() => {
  let parts;
  let step = 1;
  let previous = 0;
  let lastTime = 0;
  let startTime = 0;
  let initial = [];
  let state = [];
  let reduced = false;

  // Keep the current progress on a key press, including interrupted transitions.
  function startChannels(count) {
    initial = Array(count).fill(0);
    state = initial.slice();
  }

  function progress(index, target, delay, duration) {
    const age = Math.max(0, lastTime - startTime);
    const fraction = reduced ? 1 : ease((age - delay) / duration);
    const start = initial[index];
    state[index] = start + fraction * (target - start);
    return state[index];
  }

  function phase(time, period, offset = 0) {
    return reduced ? 0 : Math.sin((time / period + offset) * 2 * Math.PI);
  }

  function rotate(name, angle, x, y) {
    move(name, 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  }

  function scaleAt(name, factorX, factorY, x, y) {
    const origin = 'translate(' + x + ' ' + y + ')';
    const restore = 'translate(' + -x + ' ' + -y + ')';
    move(name, origin + ' scale(' + factorX + ' ' + factorY + ') ' + restore);
  }

  function translate(name, x, y) {
    move(name, 'translate(' + x + ' ' + y + ')');
  }

  function reveal(name, value) {
    show(name, clamp(value));
    set(name, 'visibility', value > 0 ? 'visible' : 'hidden');
  }

  // A direct jump starts with earlier steps in their settled positions.
  function enterStep(next, api) {
    const old = previous;
    previous = next;
    step = next;
    startTime = api.stepStarted;
    initial = state.slice();
    if (!old || Math.abs(next - old) > 1) {
      initial = initial.map((value, index) => index < next - 1 ? 1 : 0);
    }
  }
  const clamp = x => Math.max(0, Math.min(1, x));
  const ease = x => clamp(x) ** 2 * (3 - 2 * clamp(x));
  const set = (name, key, value) => parts[name].setAttribute(key, value);
  const show = (name, value) => set(name, 'opacity', value);
  const move = (name, value) => set(name, 'transform', value);

  return {
    setup(api) {
      parts = {};
      startChannels(3);
      previous = 0;
      for (const node of api.slide.querySelectorAll('[id^="lamp-spill-"]')) {
        parts[node.id.slice(11)] = node;
      }
    },
    step(n, api) {
      enterStep(n, api);
    },
    draw(api, t, dt) {
      lastTime = t;
      reduced = api.reducedMotion === true;
      // The two sides of the footprint reach their dark boundaries
      // at the same instant, one screen second in.
      const first = progress(0, 1, 0, 1);
      const turn = progress(1, step >= 2 ? 1 : 0, 0, 1.2);
      const fadeRight = progress(2, step >= 2 ? 1 : 0, .12, .82);
      const breath = phase(t, 3.7);
      const sway = phase(t, 4.2, .15);

      // Preserve a dark gap even at the wide setting.
      const width = first * (1 + .11 * turn);
      // The shutter hinges stay attached to the lip of the housing.
      // Open them before the full pool of light reaches the floor.
      const opening = ease(first * 3);
      const leftHinge = 1074;
      const rightHinge = 1266;
      const hingeHeight = 434;
      const shutterAngle = 17 * (1 - opening);
      rotate('flapLeft', -shutterAngle, leftHinge, hingeHeight);
      rotate('flapRight', shutterAngle, rightHinge, hingeHeight);
      reveal('aperture', opening);

      // The cone follows the same change in width as the floor patch.
      // Pin its top to the aperture so the source does not widen.
      const cone = Math.min(1, first * 4);
      reveal('beam', cone);
      const halfSpan = 260 * width;
      const floorLeft = 1170 - halfSpan;
      const floorRight = 1170 + halfSpan;
      const beamPath = 'M1080 467H1260L' + floorRight + ' 689H' + floorLeft + 'Z';
      set('beam', 'transform', 'translate(0 0)');
      parts.beam.firstElementChild.setAttribute('d', beamPath);
      reveal('centre', first);
      scaleAt('centre', width, 1, 1170, 738);

      // Let the separate pools of light emerge after the central pool.
      const spill = ease((first - .52) / .48);
      reveal('left', spill * (1 - .63 * turn));
      reveal('right', spill * (1 - .72 * fadeRight));
      reveal('labels', spill);

      // The hand follows the rotating rim and the shoulder follows the
      // breathing motion. Keep the fingers at the top of the dial.
      const angle = 22 * turn;
      rotate('ring', angle, 1310, 415);
      const radians = angle * Math.PI / 180;
      const gripX = 1310 + 43 * Math.sin(radians);
      const gripY = 415 - 43 * Math.cos(radians);
      const shoulderY = 375 + 2 * breath;
      const delta = Math.atan2(shoulderY - gripY, 1620 - gripX);
      const base = Math.atan2(375 - 372, 1620 - 1310);
      const armAngle = (delta - base) * 180 / Math.PI;
      const armLength = Math.hypot(1620 - gripX, shoulderY - gripY);
      const extension = armLength / Math.hypot(310, 3);
      move('reach', `translate(1620 ${shoulderY}) rotate(${armAngle})
        scale(${extension} 1) translate(-1620 -375)`);
      translate('breath', 0, breath * 2);
      translate('lead', 0, sway * 1.6);
    },
    dispose() {
      parts = null;
    },
  };
})());
