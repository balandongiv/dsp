Scene.register('why-giant-star', (() => {
  const TAU = Math.PI * 2;
  const CENTER = ' 1610 656';
  const LIGHT_START = 508;
  const LIGHT_END = 1199;
  const LIGHT_WIDTH = LIGHT_END - LIGHT_START;
  const WAVE_SPEED = 156;
  const ids = ['surface', 'surface-marker', 'brightness', 'cutaway', 'core-wheel',
    'spectrum', 'inference-label', 'spectral-curve', 'curve', 'wave-front',
    'coupling', 'transfer', 'peaks', 'peak-left', 'peak-mid', 'peak-right'];
  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const ease = x => {
    const u = clamp(x);
    return u * u * (3 - 2 * u);
  };
  let el;
  let current;
  let previous;
  let cueStart;
  const write = (id, key, value) => el[id].setAttribute(key, value);
  const rotate = (id, degrees) => write(id, 'transform', 'rotate(' + degrees + CENTER + ')');

  // The same brightness signal is sampled across the light travel path.
  const light = t => 0.66 * Math.sin(TAU * 0.93 * t) + 0.34 * Math.sin(TAU * 2.21 * t + 0.8);
  const curveY = (x, t) => {
    const delay = (LIGHT_END - x) / WAVE_SPEED;
    const gain = Math.min(1, (x - LIGHT_START) / 34, (LIGHT_END - x) / 34);
    return 648 - 22 * gain * light(t - delay);
  };

  function drawLight(t) {
    const samples = [];
    for (let i = 0; i <= 92; i++) {
      const x = LIGHT_START + LIGHT_WIDTH * i / 92;
      const y = curveY(x, t);
      samples.push((i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1));
    }
    write('curve', 'd', samples.join(' '));
    const offset = (t * WAVE_SPEED) % LIGHT_WIDTH;
    const x = LIGHT_END - offset;
    write('wave-front', 'transform', 'translate(' + x + ' ' + curveY(x, t) + ')');
    write('wave-front', 'opacity', clamp(Math.min(offset, LIGHT_WIDTH - offset) / 34));
    write('brightness', 'opacity', 0.10 + 0.07 * light(t));
  }

  // Draw an illustrative resolving response with no frequency or power values.
  // A wider response blends the same three lines into one smooth maximum.
  function drawSpectrum(u, rise) {
    const halfSpacing = 36 * u;
    const sigma = 43 - 33 * u;
    const left = 613;
    const right = 1069;
    const center = 845;
    const base = 813;
    const samples = ['M' + left + ' ' + base];
    for (let x = left; x <= right; x += 3) {
      const gaussian = dx => Math.exp(-0.5 * (dx / sigma) ** 2);
      const response = gaussian(x - center + halfSpacing) * 0.8 + gaussian(x - center) +
        gaussian(x - center - halfSpacing) * 0.8;
      const y = base - rise * 58 * response / (1 + 1.6 * (1 - u) ** 2);
      samples.push('L' + x + ' ' + y.toFixed(1));
    }
    samples.push('L' + right + ' ' + base + ' Z');
    write('spectral-curve', 'd', samples.join(' '));
    const peaks = [['peak-left', center - halfSpacing, 0.8], ['peak-mid', center, 1],
      ['peak-right', center + halfSpacing, 0.8]];
    for (const [id, x, strength] of peaks) {
      const y = base - 58 * rise * strength;
      write(id, 'd', 'M' + x + ' ' + (y - 10) + ' V' + base);
    }
    write('peaks', 'opacity', ease((u - 0.82) / 0.18));
  }

  // Carry the telescope readout into the spectrum panel after the processing cue.
  function drawTransfer(t, rise) {
    const local = (t * 1.15) % 1;
    const x0 = 511;
    const y0 = curveY(x0, t);
    const y1 = 755;
    const x1 = 581;
    const q = 1 - local;
    const x = q ** 3 * x0 + 3 * q ** 2 * local * x0 + 3 * q * local ** 2 * x0 + local ** 3 * x1;
    const y = q ** 3 * y0 + 3 * q ** 2 * local * y1 + 3 * q * local ** 2 * y1 + local ** 3 * y1;
    write('coupling', 'd', 'M' + x0 + ' ' + y0 + ' C' + x0 + ' ' + y1 + ' ' + x0 + ' ' + y1 + ' ' + x1 + ' ' + y1);
    write('coupling', 'opacity', rise);
    write('transfer', 'cx', x);
    write('transfer', 'cy', y);
    write('transfer', 'opacity', rise * ease(Math.min(local, 1 - local) * 9));
  }

  function drawModel(t, reveal) {
    const surfaceAngle = t * 36 % 360;
    const coreAngle = t * 360 % 360;
    rotate('surface', surfaceAngle);
    rotate('surface-marker', surfaceAngle);
    rotate('core-wheel', coreAngle);
    write('cutaway', 'opacity', reveal);
    write('inference-label', 'opacity', reveal);
  }

  return {
    setup(api) {
      el = Object.fromEntries(ids.map(id => [id, api.slide.querySelector('#why-giant-star-' + id)]));
      current = 1;
      previous = 1;
      cueStart = 0;
    },

    step(n, api) {
      previous = current;
      current = n;
      cueStart = api.stepStarted || 0;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - cueStart);
      drawLight(t);
      const visible = current >= 2;
      const modelVisible = current === 2 ? ease((elapsed - 0.45) / 0.8) : Number(current === 3);
      drawModel(t, modelVisible);
      write('spectrum', 'opacity', visible ? 1 : 0);
      if (!visible) return;

      const rise = current === 2 && previous <= current ? ease(elapsed / 0.6) : 1;
      let split = ease((elapsed - 0.55) / 1.05);
      if (current === 3) {
        // Enter on the resolved lines. Merge and recover without disturbing the star.
        const phase = TAU * Math.max(0, elapsed - 0.35) / 4.6;
        split = 0.5 + 0.5 * Math.cos(phase);
      } else if (previous > current) {
        split = 1;
      }
      drawSpectrum(split, rise);
      drawTransfer(t, rise);
    },

    dispose() {
      el = null;
    },
  };
})());
