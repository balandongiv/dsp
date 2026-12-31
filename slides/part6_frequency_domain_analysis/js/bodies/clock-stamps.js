Scene.register('clock-stamps', (() => {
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
    if (!transition || step === 2) return target;

    // Keep both hands in phase with the pointer even during an early advance.
    // The final step frees the hands from the completed sweep and holds the tape.
    const blend = ease(elapsed / 0.42);
    const result = {};
    for (const key of Object.keys(target)) {
      const initial = transition[key];
      result[key] = initial + (target[key] - initial) * blend;
    }
    if (step === 2) result.turns = result.sweep;
    return result;
  }

  function translate(name, x, y) {
    set(name, 'transform', 'translate(' + x + ' ' + y + ')');
  }

  function show(name, amount) {
    set(name, 'opacity', clamp(amount));
  }

  const startX = 565;
  const travel = 680;
  const rates = [3, 8];
  const centreY = [645, 785];
  const sweepSeconds = 2;
  const firstMovement = 0.1;

  function destination(stage, seconds) {
    const progress = stage === 1
      ? firstMovement * (1 - Math.exp(-seconds / 3))   // both hands leave the top slowly and are still moving when the next step comes
      : stage === 2
        ? clamp((transition ? transition.sweep : firstMovement) + seconds / sweepSeconds)
        : 1;
    return {
      sweep: progress,
      cards: stage === 3 ? ease(seconds / 0.85) : 0,
      turns: stage === 3 ? 1 + seconds / sweepSeconds : progress
    };
  }

  function position(fraction) {
    return startX + travel * fraction;
  }

  function turn(name, angle, x = 0, y = 0) {
    set(name, 'transform', 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  }

  function recordReturns(row, progress) {
    // An impression is centred exactly where the hand completes its turn.
    // Its position is fixed even when the press moves on to the next mark.
    const count = rates[row];
    const baseline = centreY[row];
    const completedTurns = progress * count;
    for (let index = 0; index < count; index++) {
      const stamp = 'mark' + row + index;
      const returnNumber = index + 1;
      const fraction = returnNumber / count;
      const elapsed = (completedTurns - returnNumber) * sweepSeconds / count;
      const visible = elapsed >= 0 ? 1 : 0;
      const ink = 0.84 + 0.16 * ease(elapsed / 0.08);
      const centre = position(fraction);
      show(stamp, visible);
      set(stamp, 'transform', 'translate(' + centre + ' ' + baseline + ') scale(' + ink + ')');
    }
  }

  function workPress(row, progress, time) {
    const count = rates[row];
    const phase = progress * count;
    const distanceToReturn = Math.abs(phase - Math.round(phase));
    const nearReturn = 1 - ease(distanceToReturn / 0.2);
    const stroke = phase < 0.5 ? 0 : nearReturn;
    const y = centreY[row];
    const park = ease((time - start - 1.8) / 0.25);
    const lift = step === 3 ? 1 : step === 2 ? park : 0;
    show('press' + row, 1 - lift);
    const x = position(progress);
    const height = y - 8 + 19 * stroke - 42 * lift;
    translate('press' + row, x, height);
    turn('arm' + row, -18 * stroke, 0, -53);

    // The feed wheels follow the sweep, while the tape retains the impressions.
    const angle = progress * travel / 20 * 180 / Math.PI;
    for (let side = 0; side < 2; side++) {
      const wheel = 'roller' + row + side;
      const pivot = 542 + side * 780;
      set(wheel, 'transform', 'translate(' + pivot + ' ' + y + ') rotate(' + angle + ')');
    }
  }

  function hangCard(row, state, time) {
    const fraction = state.cards;
    const x = 1245 + 115 * fraction;
    const y = centreY[row] - 24 * (1 - fraction);
    const swing = Math.sin(time * 3.4 + row) * 2;
    const rotation = swing * fraction;
    const card = 'count' + row;
    show(card, fraction);
    set(card, 'transform', 'translate(' + x + ' ' + y + ') rotate(' + rotation + ' 0 -40)');
  }

  function paint(state, time) {
    translate('pointer', position(state.sweep), 0);
    for (let row = 0; row < rates.length; row++) {
      const revolutions = state.turns * rates[row];
      turn('hand' + row, 360 * revolutions);
      recordReturns(row, state.sweep);
      workPress(row, state.sweep, time);
      hangCard(row, state, time);
    }
  }

  return {
    setup(api) {
      parts = {};
      for (const name of 'pointer hand0 hand1 roller00 roller01 roller10 roller11 press0 press1 arm0 arm1 count0 count1 mark00 mark01 mark02 mark10 mark11 mark12 mark13 mark14 mark15 mark16 mark17'.split(' ')) {
        parts[name] = api.slide.querySelector('#clock-stamps-' + name);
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
