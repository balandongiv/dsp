Scene.register('why-tides', (() => {
  let parts, step;
  const clamp = x => Math.max(0, Math.min(1, x));
  const ease = x => clamp(x) ** 2 * (3 - 2 * clamp(x));

  function set(name, key, value) {
    parts[name].setAttribute(key, value);
  }

  let previous, start, transition;

  // Preserve the visible state when an arrow key interrupts a moving part.
  // A direct entry to a later step starts with all earlier actions complete.
  function poseAt(time) {
    const elapsed = Math.max(0, time - start);
    const target = destination(step, elapsed);
    if (!transition) return target;

    const blend = ease(elapsed / 0.42);
    const result = {};
    for (const key of Object.keys(target)) {
      const initial = transition[key];
      result[key] = initial + (target[key] - initial) * blend;
    }
    return result;
  }

  function translate(name, x, y) {
    set(name, 'transform', 'translate(' + x + ' ' + y + ')');
  }

  function show(name, amount) {
    set(name, 'opacity', clamp(amount));
  }

  const span = 370;
  const period = 3;
  const inputY = [570, 620];
  const radii = [61, 45, 54];

  function destination(stage, elapsed) {
    return {
      connected: stage >= 2 ? ease(elapsed / 0.45) : 0,
      draw: stage >= 2 ? clamp(elapsed / period) : 0,
      crest: stage === 3 ? ease(elapsed / 0.6) : 0
    };
  }

  // Two representative cosine shapes illustrate the addition.
  // The paper, the pen and the water all use this same displacement.
  function contribution(index, fraction) {
    const phase = 2 * Math.PI * fraction;
    return index === 0 ? 19 * Math.cos(phase) : 13 * Math.cos(2 * phase);
  }

  function total(fraction) {
    return contribution(0, fraction) + contribution(1, fraction);
  }

  function makeCurve(origin, length, limit, ordinate) {
    const points = [];
    for (let index = 0; index <= 96; index++) {
      const fraction = index * limit / 96;
      const x = origin + fraction * length;
      points.push(x.toFixed(2) + ' ' + ordinate(fraction).toFixed(2));
    }
    return 'M' + points.join(' L');
  }

  function turnMachine(time) {
    const distance = time * 90;
    for (let i = 0; i < radii.length; i++) {
      const angle = distance / radii[i] * 180 / Math.PI * (i === 1 ? -1 : 1);
      const centre = 1010 + i * 129;
      set('pulley' + i, 'transform', 'translate(' + centre + ' 367) rotate(' + angle + ')');
    }
  }

  function moveInputs(phase, state) {
    for (let i = 0; i < 2; i++) {
      const height = fraction => inputY[i] - contribution(i, fraction);
      const line = parts['wave' + i].firstElementChild;
      line.setAttribute('d', makeCurve(960, span, 1, height));
      const x = 960 + phase * span;
      const y = height(phase);
      const feed = state.connected * ease((phase - 0.85) / 0.15);
      const junctionX = x + (1370 - x) * feed;
      const junctionY = y + (454 - y) * feed;
      translate('tip' + i, junctionX, junctionY);
      const fade = Math.min(ease(phase * 18), ease((1 - phase) * 18));
      show('tip' + i, fade);
    }
    show('junction', state.connected);
  }

  function drawPrediction(phase, state) {
    show('output', state.connected);
    const height = fraction => 409 - total(fraction) * 1.35;
    const line = parts.sum.firstElementChild;
    const length = state.draw >= 1 ? 1 : phase;
    line.setAttribute('d', makeCurve(1420, 350, length, height));
    const penX = 1420 + 350 * phase;
    const penY = height(phase);
    translate('pen', penX, penY);
    const visible = Math.min(ease(phase * 18), ease((1 - phase) * 18));
    show('pen', visible);
    show('sum', 0.86 + 0.14 * state.crest);
    const cord = parts.cord.firstElementChild;
    const route = 'M949 412 L949 367 A61 61 0 0 1 1071 367 L1094 367 ' +
      'A45 45 0 0 0 1184 367 L1214 367 A54 54 0 0 1 1322 367 H1370 V454';
    const tail = ' H1390 V' + (penY - 68) + ' H' + penX;
    cord.setAttribute('d', route + (state.connected > 0 ? tail : ''));
  }

  function moveHarbour(phase, time, state) {
    const lift = total(phase) * state.connected;
    const waterline = 761 - lift;
    const deck = waterline - 22;
    const surface = parts.water.firstElementChild;
    surface.setAttribute('d', 'M0 ' + waterline + ' H1920 V864 H0Z');
    set('vessel', 'transform', 'translate(185 ' + deck + ') scale(0.76)');
    const end = deck - 17;
    const slack = Math.max(0, 745 - end);
    const rope = parts.line.firstElementChild;
    rope.setAttribute('d', 'M219 660 Q350 ' + (end + slack * 0.38) + ' 532 ' + end);
    for (let i = 0; i < 4; i++) {
      const drift = 15 * Math.sin(time * (0.7 + i * 0.18) + i);
      translate('ripples' + i, drift, 79 - i * 18 - lift * (1 - i / 4));
    }
  }

  function paint(state, time) {
    const phase = (time / period) % 1;
    turnMachine(time);
    moveInputs(phase, state);
    drawPrediction(phase, state);
    moveHarbour(phase, time, state);
  }

  return {
    setup(api) {
      parts = {};
      for (const name of 'water vessel line ripples0 ripples1 ripples2 ripples3 pulley0 pulley1 pulley2 cord wave0 wave1 tip0 tip1 junction output sum pen'.split(' ')) {
        parts[name] = api.slide.querySelector('#why-tides-' + name);
      }
      step = 1;
      previous = 0;
      start = 0;
      transition = null;
    },

    step(n, api) {
      if (n === step && previous !== 0) return;
      const now = api.stepStarted;
      const snapshot = previous === 0 ? null : poseAt(now);
      previous = step;
      step = n;
      start = now;
      transition = snapshot;
    },

    draw(api, t) {
      const pose = poseAt(t);
      paint(pose, t);
    },

    dispose() {
      parts = null;
      transition = null;
    }
  };
})());
