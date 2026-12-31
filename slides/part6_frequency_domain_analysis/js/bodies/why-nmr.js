Scene.register('why-nmr', (() => {
  const clamp = value => Math.min(1, Math.max(0, value));
  const smooth = value => {
    const u = clamp(value);
    return u * u * (3 - 2 * u);
  };
  const start = 1270;
  const width = 522;
  const middle = 620;
  const count = 360;
  const stations = 18;
  const duration = 2;
  let step = 1;
  let parts;

  // The display is schematic. The envelope dies away over the response
  // interval and the spectrum has no calibrated heights or frequency labels.
  function response(u) {
    const envelope = (1 - u) * Math.exp(-2 * u);
    return middle - 39 * envelope * Math.sin(20 * Math.PI * u);
  }

  function waveform(progress, fold) {
    const vertices = [];
    const last = Math.floor(count * progress);
    for (let i = 0; i <= last; i++) {
      const u = i / count;
      const x = start + u * width;
      const y = response(u);
      const toward = 1531 + (x - 1531) * (1 - fold);
      const level = y + (641 - y) * fold;
      vertices.push(toward.toFixed(2) + ' ' + level.toFixed(2));
    }
    return 'M' + vertices.join('L');
  }

  function scan(t) {
    // The selector dwells at a tick and moves only during the short
    // transition to the next tick. The full pass runs independently of steps.
    const travel = t / 1.8;
    const index = Math.floor(travel);
    const between = smooth((travel - index - 0.4) / 0.6);
    const location = index % stations + between;
    const x = 296 + 19 * location;
    const angle = -120 + 240 * location / stations;
    parts.pointer.setAttribute('transform', 'translate(' + x + ' 0)');
    parts.dial.setAttribute('transform', 'rotate(' + angle + ')');
    const fade = Math.min(1, (stations - location) * 4);
    parts.pointer.setAttribute('opacity', fade);
  }

  function cable(path, progress, visible) {
    const length = path.length;
    // Use the measured path length so the pulse reaches the tube exactly
    // when the sample begins to ring. The return lead runs in reverse.
    const position = length * clamp(progress);
    path.element.setAttribute('stroke-dashoffset', 24 - position);
    path.element.setAttribute('opacity', visible ? 1 : 0);
  }

  function excite(time) {
    const pulse = time / 0.55;
    const returning = (time - 0.55) / 0.45;
    cable(parts.pulse, pulse, time >= 0 && pulse < 1);
    cable(parts.returning, returning, returning >= 0 && returning < 1);
    const since = Math.max(0, time - 0.55);
    const strength = clamp(1 - since / duration);
    const movement = Math.sin(2 * Math.PI * since * 3);
    const radius = 1 + 0.24 * movement * strength;
    parts.ring.setAttribute('opacity', time >= 0.55 ? strength : 0);
    parts.ring.setAttribute('transform', 'translate(960 501) scale(' + radius + ' 1) translate(-960 -501)');
    const bend = 4 * movement * strength;
    parts.field.setAttribute('transform', 'translate(0 ' + bend + ')');
    parts.field.setAttribute('opacity', time >= 0.55 ? strength : 0);
  }

  function readout(time) {
    const progress = clamp((time - 1) / duration);
    const fold = step === 3 ? smooth(time / 1.05) : 0;
    const rise = step === 3 ? smooth((time - 0.85) / 0.85) : 0;
    const active = step > 1;
    const fraction = step === 3 ? 1 : progress;
    const x = start + width * fraction;
    const y = response(fraction);
    const dot = active && progress > 0 && progress < 1 && step === 2;
    parts.pickup.setAttribute('opacity', dot ? 1 : 0);
    parts.pickup.setAttribute('transform', 'translate(' + x + ' ' + y + ')');
    parts.signal.setAttribute('opacity', active ? 1 : 0);
    // Preserve the completed response during the hold. A small readout
    // marker continues to move along the stored trace without another pulse.
    if (step === 2 && progress === 1) {
      const review = (time - 3) / duration % 1;
      const reviewX = start + width * review;
      parts.pickup.setAttribute('transform', 'translate(' + reviewX + ' ' + response(review) + ')');
      parts.pickup.setAttribute('opacity', Math.min(1, review * 20, (1 - review) * 20));
    }
    parts.signal.setAttribute('d', waveform(fraction, fold));
    parts.converter.setAttribute('opacity', step === 3 ? 1 - fold : 0);
    parts.converter.setAttribute('transform', 'translate(' + (1270 + 474 * fold) + ' 581)');
    parts.bars.forEach((bar, index) => {
      // Every component starts on the same baseline and rises at the
      // same instant. These display proportions carry no numeric scale.
      const scale = rise * (0.72 + 0.25 * Math.cos(index * Math.PI / 2));
      const transform = 'translate(0 641) scale(1 ' + scale + ') translate(0 -641)';
      bar.setAttribute('transform', transform);
      bar.setAttribute('opacity', rise);
    });
  }

  return {
    setup(api) {
      const find = id => api.slide.querySelector('#why-nmr-' + id);
      const path = id => find(id).querySelector('path');
      const lead = id => {
        const element = path(id);
        return { element, length: element.getTotalLength() };
      };
      parts = {
        pointer: find('pointer'),
        dial: find('turn'),
        pulse: lead('pulse'),
        returning: lead('return'),
        ring: find('ring'),
        field: find('field'),
        signal: path('signal'),
        converter: find('converter'),
        pickup: find('pickup'),
        bars: Array.from({ length: 5 }, (_, i) => find('bar' + i))
      };
    },

    step(n) {
      step = n;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      scan(t);
      excite(step === 2 ? elapsed : -1);
      readout(elapsed);
    },

    dispose() {
      parts = null;
    }
  };
})());
