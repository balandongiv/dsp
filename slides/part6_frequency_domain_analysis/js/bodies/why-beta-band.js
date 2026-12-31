Scene.register('why-beta-band', (() => {
  let parts;
  let current = 1;
  let prior = 1;
  let first = true;

  // Keep all drawings on one clock, including during slide navigation.
  const clamp = (value) => Math.max(0, Math.min(1, value));
  const smooth = (value) => {
    const fraction = clamp(value);
    return fraction * fraction * (3 - 2 * fraction);
  };
  const mod = (value, period) => ((value % period) + period) % period;

  function set(name, attribute, value) {
    parts[name].setAttribute(attribute, value);
  }

  function visible(name, show) {
    set(name, 'visibility', show ? 'visible' : 'hidden');
  }

  function opacity(name, amount) {
    set(name, 'opacity', amount.toFixed(3));
  }

  function translate(name, x, y) {
    set(name, 'transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')');
  }

  function rotate(name, angle, x, y) {
    set(name, 'transform', 'rotate(' + angle.toFixed(2) + ' ' + x + ' ' + y + ')');
  }

  function point(name, x, y) {
    set(name, 'cx', x.toFixed(2));
    set(name, 'cy', y.toFixed(2));
  }

  function samplePath(name, start, end, count, value) {
    const commands = [];
    for (let index = 0; index <= count; index += 1) {
      const x = start + (end - start) * index / count;
      commands.push((index === 0 ? 'M' : 'L') + x.toFixed(2) + ' ' + value(x).toFixed(2));
    }
    set(name, 'd', commands.join(' '));
  }

  function layer(name, threshold, elapsed) {
    const active = current >= threshold;
    visible(name, active);
    if (active) {
      opacity(name, prior >= threshold ? 1 : smooth(elapsed / 0.28));
    }
  }

  function track(name, x, y, age, fadeIn, fadeOut) {
    point(name, x, y);
    opacity(name, smooth(age / fadeIn) * smooth(fadeOut));
  }

  function draw(api, t) {
    if (!parts) return;
    const elapsed = Math.max(0, t - (api.stepStarted ?? 0));

    // Space is illustrative. The carrier moves one slide width in four seconds.
    // The two harmonics below are drawing geometry, not sampled brain voltages.
    const travel = t * 480;
    const component = (x) => Math.sin((x - travel) / 18);
    const mixture = (x) => (
      14 * component(x) + 10 * Math.sin((x - travel) / 8.4) + 7 * Math.sin((x - travel) / 5.9)
    );
    samplePath('mix', 578, 1044, 120, (x) => 630 + mixture(x));
    const head = mod(travel, 466) + 578;
    track('front', head, 630 + mixture(head), head - 578, 24, (1044 - head) / 24);

    // The rack lifts in its guides while the incoming trace keeps its phase.
    const release = current >= 2
      ? (prior >= 2 ? 1 : smooth(elapsed / 0.65))
      : (prior >= 2 ? 1 - smooth(elapsed / 0.65) : 0);
    translate('slats', 0, -37 * release);
    layer('selected', 2, elapsed);
    const fill = prior >= 2 ? 1 : smooth((elapsed - 0.24) / 0.86);
    const waveEnd = prior >= 2 ? 1436 : 1177 + 259 * clamp((elapsed - 0.25) * 480 / 259);
    const transmitted = current >= 2 && (prior >= 2 || elapsed >= 0.25);
    visible('signal-output', transmitted);
    if (transmitted) {
      samplePath('band', 1177, waveEnd, 80, (x) => 630 + 14 * component(x));
    }

    // Unnumbered dial: only the existence of a band-power input is shown.
    // No range, numeric scale, clinical response or stimulation voltage is encoded.
    const arc = parts['gauge-fill'].firstElementChild;
    arc.setAttribute('stroke-dasharray', fill.toFixed(3) + ' 1');
    rotate('gauge-hand', 110 * fill, 1564, 625);
    // Use global time so stepping never resets the timing of a pending read.
    // The clock runs even while the lower feedback cable is still concealed.
    const second = mod(t, 1);
    const blink = Math.max(0, 1 - second / 0.27);
    opacity('read-light', 0.3 + 0.7 * blink * fill);

    layer('return-stage', 3, elapsed);
    // Follow the cable, first down from the dial, then along its lower run.
    // The start of each packet is locked to the same one-second read light.
    const distance = second * 1360;
    const returnX = distance < 49 ? 1622 : Math.max(446, 1622 - (distance - 49));
    const returnY = distance < 49 ? 747 + distance : 793 - 31 * smooth((distance - 1194) / 85);
    opacity('readback', smooth(second / 0.04) * smooth((0.95 - second) / 0.06));
    // The bead has two concentric parts and moves as one object.
    translate('readback', returnX - 1591, returnY - 793);
    const receipt = smooth((second - 0.89) / 0.04) * smooth((1 - second) / 0.04);
    opacity('receive', receipt);

  }

  return {
    setup(api) {
      const names = [
        "mix",
        "front",
        "slats",
        "band",
        "signal-output",
        "selected",
        "gauge-fill",
        "gauge-hand",
        "read-light",
        "return-stage",
        "readback",
        "receive"
      ];
      parts = Object.fromEntries(names.map((name) => [
        name,
        api.slide.querySelector('#why-beta-band-' + name),
      ]));
      current = 1;
      prior = 1;
      first = true;
    },
    step(n, api) {
      prior = first ? n : current;
      current = n;
      first = false;
    },
    draw,
    dispose() {
      parts = undefined;
    },
  };
})());
