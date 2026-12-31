Scene.register('why-probe', (() => {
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

  const waveStart = 1080;
  const waveLength = 660;
  const centreLine = 520;
  const scanStart = 1085;
  const scanLength = 705;
  const peakLocations = [1524, 1637];

  function destination(stage, seconds) {
    return {
      flight: stage === 1 ? ease(seconds / 3) : 1,
      ruler: stage >= 2 ? 1 : 0,
      scan: stage === 2 ? clamp(seconds / 2.8) : 1,
      wave: stage === 3 ? 1 : 0,
      repeat: stage === 3 ? clamp(seconds / 2) : 0
    };
  }

  function turnProminences(time) {
    // Each foot remains fixed on the limb. Only the outer plume turns.
    for (let i = 0; i < 7; i++) {
      const angle = 21 + i * 11;
      const swing = 4 * Math.sin(time * (0.7 + i * 0.09) + i);
      const pivot = 'translate(-185 850) rotate(' + angle + ') translate(0 -541)';
      set('flare' + i, 'transform', pivot + ' rotate(' + swing + ')');
    }
  }

  function showFrequency(state) {
    show('rate', state.ruler);
    const x = scanStart + scanLength * state.scan;
    translate('scan', x, 0);
    show('scan', 1 - ease((state.scan - 0.96) / 0.04));

    // Equal marker heights indicate presence, with no amplitude scale.
    // Their positions are illustrative within the reported band.
    for (let index = 0; index < peakLocations.length; index++) {
      const location = peakLocations[index];
      const rise = ease((x - location) / 85);
      const marker = 'peak' + index;
      show(marker, rise);
      set(marker, 'transform', 'translate(' + location + ' 770) scale(1 ' + rise + ')');
    }
  }

  function pointAt(fraction) {
    return {
      x: waveStart + waveLength * fraction,
      y: centreLine - 55 * Math.sin(2 * Math.PI * fraction)
    };
  }

  function drawRepeat(state) {
    show('cycle', state.wave);
    const endpoint = pointAt(state.repeat);
    const positions = [];
    const samples = 80;
    for (let index = 0; index <= samples; index++) {
      const point = pointAt(state.repeat * index / samples);
      positions.push(point.x.toFixed(2) + ' ' + point.y.toFixed(2));
    }
    const trace = parts.trace.firstElementChild;
    trace.setAttribute('d', 'M' + positions.join(' L'));
    translate('tip', endpoint.x, endpoint.y);

    // The same horizontal endpoint defines the moving bracket cap.
    const bracket = parts.span.firstElementChild;
    bracket.setAttribute('d', 'M1080 591 V615 H' + endpoint.x + ' V591');
    show('span', ease(state.repeat * 12));
  }

  function paint(state, time) {
    turnProminences(time);
    const x = 1170 + 510 * state.flight;
    translate('probe', x, 282);
    const leader = parts.lead.firstElementChild;
    leader.setAttribute('d', 'M' + x + ' 428 Q' + x + ' 435 ' + (x - 30) +
      ' 435 H1120 Q1080 435 1080 520');
    // Follow the instrument boom with a second, fine stroke as the time view opens.
    // The advancing end stays attached to the elbow and then reaches the trace origin.
    const path = parts.lead.firstElementChild;
    const length = path.getTotalLength();
    const travelled = length * ease(state.wave);
    const active = parts.signal.firstElementChild;
    active.setAttribute('d', path.getAttribute('d'));
    active.setAttribute('stroke-dasharray', travelled + ' ' + length);
    show('signal', state.wave * (1 - ease(state.repeat * 3)));
    showFrequency(state);
    drawRepeat(state);
  }

  return {
    setup(api) {
      parts = {};
      for (const name of 'probe rate scan peak0 peak1 cycle trace span tip lead signal flare0 flare1 flare2 flare3 flare4 flare5 flare6'.split(' ')) {
        parts[name] = api.slide.querySelector('#why-probe-' + name);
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
