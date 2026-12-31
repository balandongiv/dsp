Scene.register('why-detector-time', (() => {
  const start = 110;
  const finish = 1810;
  const burst = 950;
  const merger = 1580;
  const centreX = 1500;
  const centreY = 429;
  const span = finish - start;
  const speed = span / 3;
  let elements;
  let stage = 1;
  let entry = start;
  let lastFront = start;
  let angleOffset = 0;
  let lastAngle = 0;

  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function smooth(value) {
    const x = clamp(value);
    return x * x * (3 - 2 * x);
  }

  // The ruler is linear. The separation between the two events
  // fixes its scale; the trace itself has no calibrated amplitude.
  function strain(x) {
    const distance = merger - x;
    const phase = 0.028 * x + 12 * Math.exp(-Math.max(0, distance) / 160);
    const amplitude = 5 + 28 * Math.exp(-Math.abs(distance) / 145);
    return 750 - amplitude * Math.sin(phase);
  }

  function instrument(x) {
    const offset = x - burst;
    const envelope = Math.max(0, 1 - Math.abs(offset) / 32);
    return strain(x) - 57 * envelope * Math.cos(offset * 0.32);
  }

  function pathBetween(first, last, value) {
    let result = 'M' + first + ' ' + value(first).toFixed(2);
    for (let x = first + 2; x < last; x += 2) {
      result += 'L' + x + ' ' + value(x).toFixed(2);
    }
    return result + 'L' + last.toFixed(2) + ' ' + value(last).toFixed(2);
  }

  function move(name, x, y) {
    elements[name].setAttribute('transform', 'translate(' + x + ' ' + y + ')');
  }

  function show(name, opacity) {
    elements[name].setAttribute('opacity', opacity);
  }

  // The arms wind outwards from the orbit. Each wavefront propagates
  // independently of the cursor and continues after the merger.
  function waves(t, joined) {
    for (let index = 0; index < 5; index++) {
      const travel = (t * 0.32 + index / 5) % 1;
      const radius = 58 + 121 * travel;
      const winding = 1 - joined;
      let curve = '';
      for (let i = 0; i <= 96; i++) {
        const theta = i * Math.PI / 48;
        const r = radius + winding * 10 * Math.sin(2 * theta - 2 * t);
        const x = centreX + r * Math.cos(theta);
        const y = centreY + r * Math.sin(theta);
        curve += (i ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1);
      }
      const name = 'ripple' + index;
      elements[name].setAttribute('d', curve);
      show(name, Math.sin(Math.PI * travel) * 0.78);
    }
  }

  function orbit(progress, time, joined) {
    // The increasing angular speed and decreasing radius share the
    // same progress variable, so a slow replay also slows the orbit.
    const turn = 3.4 * progress + 8 * progress ** 3;
    const theta = turn + angleOffset + (stage === 1 ? time * 1.45 : 0);
    lastAngle = theta;
    const radius = 132 - 84 * progress - 48 * smooth((progress - 0.9) / 0.1);
    for (let index = 0; index < 2; index++) {
      const angle = theta + Math.PI * index;
      const x = centreX + radius * Math.cos(angle);
      const y = centreY + radius * Math.sin(angle);
      const spin = (index ? -28 : 21) * time;
      elements['star' + index].setAttribute('transform',
        'translate(' + x + ' ' + y + ') rotate(' + spin + ')');
    }
    show('orbital', 1 - joined);
    show('remnant', joined);
    const scale = 0.55 + 0.55 * smooth((progress - 0.95) / 0.05);
    elements.ring.setAttribute('transform',
      'translate(1500 429) scale(' + scale + ') translate(-1500 -429)');
  }

  function record(front, eventVisible) {
    // Retain the full recording during the slow pass. Only the
    // orange segment belongs to the instrument. It is never drawn
    // as an incoming wave or connected to either of the two stars.
    const left = burst - 32;
    const right = burst + 32;
    const end = eventVisible ? Math.min(left, front) : front;
    let line = pathBetween(start, end, strain);
    if (eventVisible && front > right) {
      line += pathBetween(right, front, strain);
    }
    elements.strain.setAttribute('d', line);
    const partial = eventVisible && front > left;
    elements.glitch.setAttribute('d', partial ? pathBetween(left, Math.min(front, right), instrument) : '');
    const pointY = partial && front <= right ? instrument(front) : strain(front);
    move('point', front, pointY);
  }

  function markInterval(progress) {
    const path = 'M1046 798V816H' + (1046 + (1525 - 1046) * progress) +
      'V798';
    elements.interval.setAttribute('d', path);
    show('bracket', progress);
  }

  return {
    setup(api) {
      elements = {};
      const keys = ['star0', 'star1', 'orbital', 'remnant', 'ring', 'strain', 'glitch',
        'point', 'replay', 'interval', 'bracket', 'burst', 'merger',
        'signal', 'ripple0', 'ripple1', 'ripple2', 'ripple3', 'ripple4'];
      for (const name of keys) {
        elements[name] = api.slide.querySelector('#why-detector-time-' + name);
      }
      stage = 1;
      lastFront = start;
      angleOffset = 0;
      lastAngle = 0;
    },
    step(n) {
      entry = n === 3 ? burst - 45 : n === 2 && stage === 1 ? lastFront : start;
      const progress = (entry - start) / (merger - start);
      angleOffset = n === 2 ? lastAngle - 3.4 * progress - 8 * progress ** 3 : 0;
      stage = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const replay = stage === 3;
      const arrival = stage === 1;
      const time = replay ? elapsed / 3 : elapsed;
      // Arrival previews the approach. Hold the trace short of the
      // burst until the lecturer advances, keeping the orbit in motion.
      const front = Math.min(arrival ? burst - 45 : finish, entry + time * speed);
      // Keep the arrival trace running in the available pre-event region.
      // The sweep returns to the left only after the initial record is full.
      const preview = arrival && front === burst - 45;
      const sweep = start + (time * speed) % (burst - 45 - start);
      lastFront = front;
      const offset = (front - start) / (merger - start);
      const progress = clamp(offset);
      const joined = smooth((front - merger) / 24);
      orbit(progress, replay ? t / 3 : t, joined);
      waves(t, joined);
      elements.signal.setAttribute('d', pathBetween(296, 332,
        x => 669 + 5 * Math.sin((x - 296) * 0.37 - t * 4)));
      record(replay ? finish : front, !arrival);
      show('point', replay ? 0 : 1);
      if (preview) {
        move('point', sweep, strain(sweep));
        show('point', Math.min(1, (sweep - start) / 30, (front - sweep) / 30));
      }
      show('replay', replay ? 1 : 0);
      const onBurst = Math.abs(front - burst) < 32;
      move('replay', front, onBurst ? instrument(front) : strain(front));
      show('burst', replay ? 1 : smooth((front - burst) / 40));
      show('merger', replay ? 1 : smooth((front - merger) / 48));
      markInterval(replay ? 1 : smooth((front - merger) / 175));
    },
    dispose() {
      elements = null;
    }
  };
})());
