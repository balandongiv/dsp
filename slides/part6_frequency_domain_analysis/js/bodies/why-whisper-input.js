Scene.register('why-whisper-input', (() => {
  const prefix = '#why-whisper-input-';
  const parts = Object.create(null);
  const names = [
    'mouth',
    'mic',
    'wave',
    'tip',
    'blade',
    'features',
    'sweep',
    'roller568',
    'roller776',
    'roller984',
    'roller1192',
    'roller1400',
    'tile0',
    'tile1',
    'tile2',
    'tile3',
    'tile4',
    'tile5',
    'tile6',
    'tile7',
    'tile8'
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


  // The path is a schematic audio pictogram. Its advancing tip runs
  // from the microphone to the cutting station in three screen seconds.
  function audioPath(t, fraction) {
    const start = 410;
    const end = mix(start, 582, fraction);
    const samples = Math.ceil((end - start) / 3);
    const path = [];
    for (let i = 0; i <= samples; i += 1) {
      const x = Math.min(end, start + i * 3);
      const edge = Math.min(1, (x - start) / 18, (end - x) / 18);
      const phase = (x - start) / 8 - 6 * t;
      const y = 668 + 20 * edge * Math.sin(phase);
      const command = i === 0 ? 'M' : 'L';
      path.push(command + x.toFixed(2) + ' ' + y.toFixed(2));
    }
    parts.wave.firstElementChild.setAttribute('d', path.join(' '));
    move('tip', end, 668);
  }

  // The model intake hides each column as it arrives. The belt carries
  // the oldest column furthest right, with a fixed gap to the next one.
  function conveyor(distance, count) {
    const start = 746;
    const end = 1382;
    const spacing = 71;
    for (let index = 0; index < 9; index += 1) {
      const name = 'tile' + index;
      const position = start + (distance - index * spacing + 9 * spacing) % (9 * spacing);
      const entering = ease((position - start) / 25);
      const exiting = ease((end - position) / 42);
      const visible = index < count && distance >= index * spacing;
      move(name, position, 637);
      show(name, visible ? entering * exiting : 0);
    }

    // The roller radius converts the belt displacement to a face rotation.
    const degrees = distance / 15 * 180 / Math.PI;
    for (const x of [568, 776, 984, 1192, 1400]) {
      const name = 'roller' + x;
      const transform = 'translate(' + x + ' 785) rotate(' + degrees + ')';
      set(name, 'transform', transform);
    }
  }

  // Each cut is linked to the arrival of a fresh column at the belt.
  // The tool descends and retracts within one pitch of travel.
  function cut(distance, active) {
    const phase = distance % 71 / 71;
    const down = ease(phase / 0.22);
    const up = ease((phase - 0.22) / 0.3);
    move('blade', 0, active ? 16 * (down - up) : 0);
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

      // Speech changes the mouth opening, while the suspended capsule
      // responds with a much smaller motion inside its fixed shock mount.
      const opening = 0.62 + 0.26 * Math.sin(7 * t) + 0.12 * Math.sin(11 * t);
      set('mouth', 'transform', 'translate(68 33) scale(1 ' + opening + ')');
      move('mic', 341, 510 + 1.3 * Math.sin(t * 5));

      const fraction = step === 1 ? Math.min(1, elapsed / 3) : 1;
      audioPath(t, fraction);
      show('features', progress(2, elapsed, 0.4));

      // The first tile moves out only after the waveform has arrived.
      // Subsequent steps start with the previous result already in place.
      // Travel is measured in screen pixels. The window duration printed
      // on the cutter is a property of the input, independent of the
      // illustrated movement of the conveyor and its rollers.
      const first = progress(1, elapsed, 1.4, 3);
      const distance = step === 1 ? 110 * first : 110 + Math.max(0, t - 4.4) * 96;
      const count = step === 1 ? 1 : 9;
      conveyor(distance, count);
      cut(distance, fraction === 1);

      // Keep the sweep within the input lane. The cursor repeats as
      // successive columns pass, without resetting the belt itself.
      const cursor = 750 + (elapsed * 180) % 611;
      move('sweep', cursor, 637);
      show('sweep', progress(3, elapsed, 0.3));
    },
  };
})());
