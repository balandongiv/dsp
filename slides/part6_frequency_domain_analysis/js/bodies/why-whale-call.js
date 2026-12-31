Scene.register('why-whale-call', (() => {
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
      for (const node of api.slide.querySelectorAll('[id^="why-whale-call-"]')) {
        parts[node.id.slice(15)] = node;
      }
    },
    step(n, api) {
      enterStep(n, api);
    },
    draw(api, t, dt) {
      lastTime = t;
      reduced = api.reducedMotion === true;
      // The float, surface and animal move on their own rhythms.
      const bob = 7 * phase(t, 3.6);
      const roll = 2.2 * phase(t, 4.8, .2);
      const swim = 9 * phase(t, 6.2);
      const pitch = 1.1 * phase(t, 5.8, .4);
      translate('surface', 8 * phase(t, 5), bob * .45);
      translate('swell', 13 * phase(t, 4.5), 3 * phase(t, 3.5));
      translate('current', 18 * phase(t, 7), 2 * phase(t, 6));
      // Set the float at the waterline, below the two sentences.
      const size = .66;
      const hullX = 956;
      const hullY = 559;
      move('float', 'translate(' + hullX + ' ' + hullY + ') scale(' + size + ') translate(-860 -500)');
      move('buoy', 'translate(0 ' + bob + ') rotate(' + roll + ' 860 500)');
      show('light', .65 + .35 * phase(t, 2.8));
      move('whale', 'translate(' + swim + ' 0) rotate(' + pitch + ' 1350 700)');
      rotate('tail', 5 * phase(t, 3.9), 1678, 684);
      rotate('fin', 4 * phase(t, 4.5, .2), 1290, 700);
      rotate('backFin', 3 * phase(t, 4.5, .3), 1272, 728);

      // Attach the flexible line to the rotating float. The token
      // follows this same geometry, through the body of the float
      // and along the connection to the display.
      const tilt = roll * Math.PI / 180;
      const anchorX = hullX - size * 34 * Math.sin(tilt);
      const anchorY = hullY + size * (bob + 34 * Math.cos(tilt));
      const wire = 'M' + anchorX + ' ' + anchorY + 'C956 698 780 647 780 711';
      for (const stroke of parts.wire.children) {
        stroke.setAttribute('d', wire);
      }
      const feedX = hullX + size * (2 + 29 * Math.sin(tilt));
      const feedY = hullY + size * (bob - 29 * Math.cos(tilt));
      const feed = 'M' + feedX + ' ' + feedY
        + 'C1040 540 1013 447 1090 447';
      parts.feeder.firstElementChild.setAttribute('d', feed);
      const signal = progress(0, 1, 0, 2);
      const connection = parts.feeder.firstElementChild;
      const cable = parts.wire.firstElementChild;
      const alongCable = signal < .46;
      const route = alongCable ? cable : connection;
      const travel = alongCable ? 1 - signal / .46 : clamp((signal - .58) / .42);
      const position = route.getPointAtLength(route.getTotalLength() * travel);
      if (signal >= .46 && signal < .58) {
        const crossing = (signal - .46) / .12;
        position.x = anchorX + (feedX - anchorX) * crossing;
        position.y = anchorY + (feedY - anchorY) * crossing;
      }
      translate('token', position.x - 780, position.y - 711);
      reveal('token', 1 - ease((signal - .95) / .05));

      // Keep the first trace as a reference during the second pass.
      const first = progress(1, step >= 2 ? 1 : 0, 0, 2);
      const replay = progress(2, step >= 3 ? 1 : 0, .65, 2);
      const display = parts.glide.firstElementChild;
      const span = display.getTotalLength();
      display.setAttribute('stroke-dasharray', span + ' ' + span);
      display.setAttribute('stroke-dashoffset', span * (1 - first));
      reveal('profile', step >= 2 ? 1 : 0);
      const location = display.getPointAtLength(span * (step === 3 ? replay : first));
      translate('tip', location.x - 1320, location.y - 455);
      reveal('tip', step === 3 ? ease(replay * 15) : 1);

      // Each arc moves towards the listening head and opens out
      // while travelling. The last arc reaches the cable first.
      const age = Math.max(0, t - startTime);
      reveal('calls', step === 3 && !reduced ? 1 : 0);
      for (let index = 0; index < 3; index++) {
        const fraction = clamp((age - index * .17) / 1.15);
        const x = (1 - fraction) * (982 + swim) + fraction * 810;
        const y = 717 + 37 * fraction;
        const radius = 1 + .25 * fraction;
        const arc = 'translate(' + x + ' ' + y + ') scale(' + radius + ') translate(-982 -717)';
        move('ring' + index, arc);
        reveal('ring' + index, ease(fraction * 7) * ease((1 - fraction) * 7));
      }
    },
    dispose() {
      parts = null;
    },
  };
})());
