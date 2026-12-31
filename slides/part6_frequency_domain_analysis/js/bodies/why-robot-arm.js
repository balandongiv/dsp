Scene.register('why-robot-arm', (() => {
  const prefix = '#why-robot-arm-';
  const parts = Object.create(null);
  const names = [
    'comparison',
    'plain-pivot',
    'plain-flex',
    'plain-chart',
    'plain-ink',
    'plain-pen',
    'shaped-pivot',
    'shaped-flex',
    'shaped-chart',
    'shaped-ink',
    'shaped-pen',
    'plain-cable',
    'shaped-cable'
  ];
  let step = 1;

  // Use the slide clock for ongoing action and the step clock for each transition.
  function setup(api) {
    for (const name of names) {
      parts[name] = api.slide.querySelector(prefix + name);
    }
    step = 1;
  }

  function dispose() {
    for (const name of names) {
      delete parts[name];
    }
  }

  function set(name, attribute, value) {
    parts[name].setAttribute(attribute, value);
  }

  function move(name, x, y) {
    set(name, 'transform', 'translate(' + x + ' ' + y + ')');
  }

  function show(name, opacity) {
    set(name, 'opacity', opacity);
  }

  function ease(value) {
    const u = Math.min(1, Math.max(0, value));
    return u * u * (3 - 2 * u);
  }

  function progress(stage, elapsed, duration, delay = 0) {
    if (step < stage) return 0;
    if (step > stage) return 1;
    return ease((elapsed - delay) / duration);
  }

  function mix(a, b, fraction) {
    return a + (b - a) * fraction;
  }


  // The common sweep occupies two seconds. On replay the arms first
  // return to the initial angle, then move through the same clockwise arc.
  function angleAt(elapsed) {
    if (step === 2) return 0;
    if (step === 1) return mix(-16, 0, ease(elapsed / 2));
    const returnStroke = ease(elapsed / 0.85);
    const forwardStroke = ease((elapsed - 0.85) / 2);
    return -16 * (returnStroke - forwardStroke);
  }

  // Use one schematic oscillation for both arms. The model reports a
  // reduction factor, so the shaped displacement is divided by 25.
  function displacement(seconds) {
    const envelope = Math.exp(-seconds / 2.6);
    const phase = seconds * Math.PI * 2.4;
    return 48 * envelope * Math.sin(phase);
  }

  // The pen moves horizontally with elapsed time and vertically with the
  // link tip. Draw up to the current instant, including the fractional sample.
  function writeTrace(name, origin, ratio, elapsed) {
    const seconds = Math.min(elapsed, 6);
    const points = [];
    const samples = Math.ceil(seconds * 20);
    for (let index = 0; index <= samples; index += 1) {
      const age = Math.min(seconds, index / 20);
      const x = origin + age * 28;
      const y = 700 + ratio * displacement(age);
      const command = index === 0 ? 'M' : 'L';
      points.push(command + x.toFixed(2) + ' ' + y.toFixed(2));
    }
    const line = parts[name + '-ink'].firstElementChild;
    line.setAttribute('d', points.join(' '));
    const penX = origin + seconds * 28;
    const penY = 700 + ratio * displacement(seconds);
    move(name + '-pen', penX, penY);
  }

  // A flexible lead starts at a fixed socket and ends at the shoulder.
  // Its slack changes as the arm turns, then settles independently.
  function cable(name, angle, t) {
    const radians = angle * Math.PI / 180;
    const endX = 24 * Math.cos(radians) + 95 * Math.sin(radians);
    const endY = 24 * Math.sin(radians) - 95 * Math.cos(radians);
    const slack = -104 + 3 * Math.sin(t * 2.3);
    const path = 'M-62 22 Q' + slack + ' -53 ' + endX + ' ' + endY;
    const lead = parts[name + '-cable'];
    lead.firstElementChild.setAttribute('d', path);
    lead.lastElementChild.setAttribute('d', path);
  }

  return {
    setup,
    dispose,
    step(n, api) {
      step = n;
      this.draw(api, api.stepStarted, 0);
    },
    draw(api, t, dt) {
      const elapsed = Math.max(0, t - api.stepStarted);

      // Keep the comparison visible throughout the replay. The trace starts
      // at the point where the arm reaches its rest position, so the large
      // displacement from the commanded movement is excluded from the plot.
      const angle = angleAt(elapsed);
      const after = step === 2 ? elapsed : Math.max(0, elapsed - 2.85);
      const swing = step === 1 ? 0 : displacement(after);
      show('comparison', progress(2, elapsed, 0.4));

      // The shoulder carries the elbow. The long link rotates by a small
      // additional angle about that elbow, with a 369 px lever to the pen.
      for (const name of ['plain', 'shaped']) {
        const ratio = name === 'plain' ? 1 : 1 / 25;
        const origin = name === 'plain' ? 752 : 1597;
        const bend = Math.asin(swing * ratio / 369) * 180 / Math.PI;
        set(name + '-pivot', 'transform', 'rotate(' + angle + ')');
        set(name + '-flex', 'transform', 'rotate(' + bend + ')');
        cable(name, angle, t);

        // A new history starts at the instant the repeat move stops.
        const revealed = step === 3 && elapsed >= 2.85;
        show(name + '-chart', revealed ? 1 : 0);
        if (revealed) {
          writeTrace(name, origin, ratio, after);
        }
      }
    },
  };
})());
