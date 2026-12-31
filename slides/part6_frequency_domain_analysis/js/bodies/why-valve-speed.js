Scene.register('why-valve-speed', (() => {
  const prefix = '#why-valve-speed-';
  const parts = Object.create(null);
  const names = [
    'rotor',
    'thread0',
    'thread16',
    'signal',
    'record',
    'speed',
    'slip',
    'cursor'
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


  // Map a moving signal to an unlabelled trace with a soft entry and exit.
  // Each sample is expressed in slide pixels and has a fixed horizontal position.
  function trace(start, baseline, count, spacing, height, phase, period) {
    const path = [];
    for (let sample = 0; sample <= count; sample += 1) {
      const x = start + spacing * sample;
      const edge = Math.min(1, sample / 8, (count - sample) / 8);
      const angle = 2 * Math.PI * sample / period + phase;
      const y = baseline + height * edge * Math.sin(angle);
      const command = sample === 0 ? 'M' : 'L';
      path.push(command + x.toFixed(2) + ' ' + y.toFixed(2));
    }
    return path.join(' ');
  }

  // The carriage runs between the two locations, with enough room to
  // enter from the right. Its lower pointer stays inside the ruler band.
  function readScale(elapsed, destination) {
    const duration = 3.1;
    const fraction = progress(3, elapsed, duration);
    const start = 1003;
    return mix(start, destination, fraction);
  }

  // A marker travels on a quadratic arc. Its control point bends the path
  // without changing the position at either end of the transfer.
  function arc(start, control, end, fraction) {
    const first = mix(start, control, fraction);
    const second = mix(control, end, fraction);
    return mix(first, second, fraction);
  }

  function turn(name, degrees, x, y) {
    set(name, 'transform', 'rotate(' + degrees + ' ' + x + ' ' + y + ')');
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

      // The face of the shaft makes one full clockwise turn per screen second.
      // This is the illustration clock. The two reported frequencies belong to the ruler.
      const angle = 360 * (t % 1);
      const radians = angle * Math.PI / 180;
      turn('rotor', angle, 0, 0);

      // The two bright strips on the stem travel around the cylinder.
      // Foreshortening at either edge keeps them within the thread outline.
      const offset = 12 * Math.sin(radians);
      const face = Math.cos(radians);
      set('thread0', 'transform', 'translate(' + offset + ' 0) scale(' + Math.abs(face) + ' 1)');
      set('thread16', 'transform', 'translate(' + -offset + ' 0) scale(' + Math.abs(face) + ' 1)');
      show('thread0', Math.max(0, face));
      show('thread16', Math.max(0, -face));

      // The short current trace is a pictogram. Its phase travels toward the results.
      set('signal', 'd', trace(780, 602, 44, 4, 15, t * 5, 18) + 'L958 602');

      // Carry the paper record from the clamp to the end of the ruler.
      // Its curved route stays clear of the sentences and the instrument label.
      const transfer = progress(1, elapsed, 2.2, 0.15);
      const recordX = arc(1158, 1000, 963, transfer);
      const recordY = arc(464, 633, 730, transfer);
      move('record', recordX, recordY);
      show('record', 1 - progress(2, elapsed, 0.28));

      // The two tags share a scale of 25 pixels per hertz.
      // Keep the role and the number on the same plate throughout the slide.
      const origin = 252;
      const slipX = origin + 2.8 * 25;
      const speedX = origin + 29.3 * 25;
      const travel = progress(2, elapsed, 1.6, 0.25);
      const appear = progress(2, elapsed, 0.32, 0.18);
      move('slip', mix(385, slipX, travel), 743);
      move('speed', mix(756, speedX, travel), 743);
      show('slip', appear);
      show('speed', appear);

      // Read from the high end of the scale, cross the speed marker,
      // then come to rest on the distinct slip location.
      const cursorX = readScale(elapsed, slipX);
      move('cursor', cursorX, 793);
      show('cursor', progress(3, elapsed, 0.2));
    },
  };
})());
