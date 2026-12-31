Scene.register('why-lake-bed', (() => {
  const motion = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)');
  const period = 2;
  const wavelength = 158;
  const recording = { left: 1124, right: 1780, baseline: 423, amplitude: 30 };
  const markerOffsets = [0, -1, 1];
  const clamp = value => Math.max(0, Math.min(1, value));
  const ease = value => {
    const fraction = clamp(value);
    return fraction * fraction * (3 - 2 * fraction);
  };

  let parts;
  let step = 1;
  let traceBefore = false;
  let bracketBefore = false;

  function drawGround(t) {
    const ground = Math.sin(2 * Math.PI * t / period);
    const displacement = 20 * ground;
    parts.town.setAttribute('transform', 'translate(' + displacement.toFixed(2) + ' 0)');

    // The rock stays fixed. The visible displacement in the clay falls with depth.
    parts.sediment.setAttribute('transform', 'matrix(1 0 ' + (-displacement / 164) +
      ' 1 ' + (displacement * 854 / 164) + ' 0)');
    parts.threads.forEach((thread, index) => {
      const x = 505 + 107 * index;
      const base = 787 + 49 * Math.sin(Math.PI * index / 8);
      const mid = (690 + base) / 2;
      const curve = 'M' + (x + displacement) + ' 697 Q' + (x + displacement * 0.66) +
        ' ' + mid + ' ' + x + ' ' + base;
      thread.setAttribute('d', curve);
    });

    // The pen is a local, schematic pickup of the very same displacement.
    const needleY = 637 - 6 * ground;
    parts.needle.setAttribute('d', 'M889 614 L896 ' + needleY.toFixed(2));
    parts.nib.setAttribute('cy', needleY.toFixed(2));
    parts.lead.setAttribute('d', 'M' + (922 + displacement).toFixed(2) +
      ' 635 C1029 635 977 423 1100 423');

    // Canopies flex slightly behind the ground motion while their trunks travel with the hut.
    parts.crowns.forEach((crown, index) => {
      const angle = 3.8 * Math.sin(Math.PI * t - 0.36 - index * 0.16);
      crown.setAttribute('transform', 'rotate(' + angle.toFixed(2) + ' 0 -33)');
    });
  }

  function sampleY(t, x) {
    const age = (recording.right - x) * period / wavelength;
    return recording.baseline - recording.amplitude * Math.sin(Math.PI * (t - age));
  }

  function drawRecording(t, age) {
    const reveal = traceBefore ? 1 : ease(age / 0.45);
    parts.recorder.setAttribute('opacity', step >= 2 ? reveal : 0);
    if (step < 2) return;

    // The right edge is now. Older samples move left at exactly one spacing per two seconds.
    // The window is already running when it becomes visible.
    const commands = [];
    for (let x = recording.left; x < recording.right; x += 5) {
      commands.push((commands.length ? 'L' : 'M') + x + ' ' + sampleY(t, x).toFixed(2));
    }
    commands.push('L' + recording.right + ' ' + sampleY(t, recording.right).toFixed(2));
    parts.wave.setAttribute('d', commands.join(' '));
    parts.front.setAttribute('cy', sampleY(t, recording.right).toFixed(2));
  }

  function drawBrackets(t, age) {
    // Use actual adjacent crests and keep each measurement above the sampled wave.
    const phaseTravel = (((t - 0.5) % period + period) % period) * wavelength / period;
    const firstX = recording.right - 2 * wavelength - phaseTravel;
    parts.brackets.forEach((bracket, index) => {
      const active = step >= (index === 0 ? 2 : 3);
      let progress = 0;
      if (active && index === 0) {
        progress = bracketBefore ? 1 : ease((age - 0.25) / 0.65);
      } else if (active) {
        progress = ease((age - (index - 1) * 0.17) / 0.6);
      }
      const x = firstX + markerOffsets[index] * wavelength;
      // At the edge of the scroll, hand the marker to the next available full crest pair.
      // The measured distance always remains an entire schematic repeat.
      const distance = Math.min(x - recording.left, recording.right - x - wavelength);
      const edge = 0.35 + 0.65 * clamp(distance / 30);
      bracket.setAttribute('opacity', progress * edge);
      bracket.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' +
        (-22 * (1 - progress)).toFixed(2) + ')');
    });
  }

  return {
    setup(api) {
      const find = suffix => api.slide.querySelector('#why-lake-bed-' + suffix);
      parts = {
        town: find('town'),
        sediment: find('sediment'),
        threads: Array.from({ length: 9 }, (_, index) => find('thread-' + index)),
        needle: find('needle'),
        nib: find('nib'),
        lead: find('lead'),
        crowns: Array.from({ length: 5 }, (_, index) => find('crown-' + index)),
        recorder: find('recorder'),
        wave: find('wave'),
        front: find('front'),
        brackets: markerOffsets.map((_, index) => find('bracket-' + index)),
      };
      step = 1;
      traceBefore = false;
      bracketBefore = false;
    },

    step(next) {
      traceBefore = step >= 2 && next >= 2;
      bracketBefore = traceBefore;
      step = next;
    },

    draw(api, t) {
      if (!parts) return;
      const age = motion?.matches ? 20 : Math.max(0, t - (api.stepStarted ?? 0));
      drawGround(t);
      drawRecording(t, age);
      drawBrackets(t, age);
    },

    dispose() {
      parts = null;
    },
  };
})());
