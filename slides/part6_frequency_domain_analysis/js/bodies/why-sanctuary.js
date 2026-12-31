Scene.register('why-sanctuary', (() => {
  let elements;
  let step = 1;
  const clamp = (value) => Math.max(0, Math.min(1, value));
  const set = (name, attribute, value) => elements[name].setAttribute(attribute, value);
  const show = (name, visible) => set(name, 'visibility', visible ? 'visible' : 'hidden');

  const WIDTH = 1920;
  const BED = 844;
  const WAVES = 5;
  const HANN_LEFT = 1285;
  const HANN_SPAN = 475;
  const HANN_BASE = 778;
  const HANN_HEIGHT = 152;
  const PASS_SECONDS = 2.6;
  const TAU = Math.PI * 2;

  function appendPoint(path, index, x, y) {
    return path + (index === 0 ? 'M' : ' L') + x.toFixed(1) + ' ' + y.toFixed(1);
  }

  function waveHeight(x, time) {
    return 5.5 * Math.sin(x / 91 - time * 1.5) + 2.3 * Math.sin(x / 53 - time * 1.08);
  }

  function drawWater(time) {
    let surface = '';
    let swell = '';
    for (let i = 0; i <= 64; i += 1) {
      const x = WIDTH * i / 64;
      surface = appendPoint(surface, i, x, 423 + waveHeight(x, time));
      swell = appendPoint(swell, i, x, 451 + 0.55 * waveHeight(x + 30, time));
    }
    set('surface', 'd', surface);
    set('water', 'd', surface + ' V' + BED + ' H0 Z');
    set('swell', 'd', swell);
  }

  function moveRig(time) {
    const boatLift = waveHeight(1560, time) * 0.53;
    const dx = 9 * Math.sin(time * 1.07);
    const dy = 6 * Math.sin(time * 1.07 - 0.55);
    set('boat', 'transform', 'translate(0 ' + boatLift + ')');
    set('winch-wheel', 'transform', 'rotate(' + 7 * Math.sin(time * 1.07) + ' 1336 346)');
    set('hydrophone', 'transform', 'translate(' + dx + ' ' + dy + ')');
    const bottomX = 1179 + dx;
    const bottomY = 474 + dy;
    set('cable', 'd', 'M1180 ' + (376 + boatLift) + ' Q' + (1165 + dx * 0.3) + ' 433 ' +
      bottomX + ' ' + bottomY);
    set('lead', 'd', 'M' + (1196 + dx) + ' ' + (588 + dy) + ' Q1232 624 1204 675 T1237 757');
    return { dx, dy };
  }

  // Wavefronts travel toward the receiver, fading at the cable rather than
  // implying an identified sound source or an annotated measured event.
  function propagateSound(time, receiver) {
    for (let i = 0; i < WAVES; i += 1) {
      const phase = (time * 0.35 + i / WAVES) % 1;
      const x = 1740 - (558 - receiver.dx) * phase;
      const y = 557 + receiver.dy * phase;
      const halfHeight = 48 + phase * 26;
      const path = 'M' + x + ' ' + (y - halfHeight) + ' Q' + (x - 78) + ' ' + y +
        ' ' + x + ' ' + (y + halfHeight);
      set('ring-' + i, 'd', path);
      set('ring-' + i, 'opacity', 0.52 * Math.min(clamp(phase / 0.14), clamp((1 - phase) / 0.21)));
    }
  }

  function moveSeaLife(time) {
    for (const [x, phase] of [[134, 0], [729, 1.3], [945, 2.8], [1869, 3.8]]) {
      const tilt = 6 * Math.sin(time * 1.32 + phase);
      set('leaves-' + x, 'transform', 'skewX(' + tilt + ')');
    }
    const turtleX = 396 + 38 * Math.sin(time * 0.36);
    const turtleY = 708 + 8 * Math.sin(time * 0.65);
    set('turtle', 'transform', 'translate(' + turtleX + ' ' + turtleY + ')');
    set('near-flipper', 'transform', 'rotate(' + (11 * Math.sin(time * 2.65)) + ' 18 22)');
    const fishX = 17 * Math.sin(time * 0.84);
    const fishY = 8 * Math.sin(time * 0.61 + 1.4);
    set('school', 'transform', 'translate(' + fishX + ' ' + fishY + ')');
  }

  // This uncalibrated trace is schematic artwork. Its motion shows acquisition
  // and the relative change at the frame ends without measured sound values.
  function signal(position) {
    return (0.68 * Math.sin(position / 9) + 0.32 * Math.sin(position / 3.8)) *
      (0.75 + 0.22 * Math.sin(position / 42));
  }

  function drawTrace(time) {
    let path = '';
    for (let i = 0; i <= 86; i += 1) {
      const x = 1048 + i * 237 / 86;
      const y = 757 - 24 * signal(x + time * 81);
      path = appendPoint(path, i, x, y);
    }
    set('raw-wave', 'd', path);
  }

  function drawFrame(time, elapsed) {
    show('processing', step >= 2);
    if (step < 2) {
      return;
    }
    const pass = clamp(elapsed / PASS_SECONDS);
    const leadingEdge = HANN_LEFT + HANN_SPAN * pass;
    const packetPhase = step === 3 ? (elapsed / PASS_SECONDS) % 1 : pass;
    const packetX = HANN_LEFT - 35 + (HANN_SPAN + 35) * packetPhase;
    show('ruler', step === 3 || pass >= 0.95);
    show('sample-band', step === 3);
    set('sample-band', 'x', packetX);
    let input = '';
    let weighted = '';
    for (let i = 0; i <= 100; i += 1) {
      const fraction = i / 100;
      const x = HANN_LEFT + HANN_SPAN * fraction;
      const window = (1 - Math.cos(TAU * fraction)) / 2;
      const contacted = clamp((leadingEdge - x + 10) / 32);
      const weight = step === 3 ? window : 1 - contacted * (1 - window);
      const value = signal(x + time * 81);
      input = appendPoint(input, i, x, HANN_BASE - 37 - 24 * value);
      weighted = appendPoint(weighted, i, x, HANN_BASE - 57 * value * weight - 57 * weight);
    }
    set('input-wave', 'd', input);
    set('weighted-wave', 'd', weighted);
    const archTop = HANN_BASE - HANN_HEIGHT * (1 - Math.cos(TAU * pass)) / 2;
    set('sweep', 'x1', leadingEdge);
    set('sweep', 'x2', leadingEdge);
    set('sweep', 'y1', archTop);
    show('sweep', pass < 1);
  }

  return {
    setup(api) {
      const names = [
        "water",
        "surface",
        "swell",
        "boat",
        "winch-wheel",
        "cable",
        "lead",
        "hydrophone",
        "turtle",
        "near-flipper",
        "school",
        "leaves-134",
        "leaves-729",
        "leaves-945",
        "leaves-1869",
        "raw-wave",
        "processing",
        "ruler",
        "sample-band",
        "input-wave",
        "weighted-wave",
        "sweep",
        "ring-0",
        "ring-1",
        "ring-2",
        "ring-3",
        "ring-4"
      ];
      elements = Object.fromEntries(names.map((name) => [name, api.slide.querySelector('#why-sanctuary-' + name)]));
      step = 1;
    },
    step(n) {
      step = n;
    },
    draw(api, t) {
      const age = Math.max(0, t - api.stepStarted);
      drawWater(t);
      const receiver = moveRig(t);
      propagateSound(t, receiver);
      moveSeaLife(t);
      drawTrace(t);
      drawFrame(t, age);
    },
    dispose() {
      elements = null;
    },
  };
})());
