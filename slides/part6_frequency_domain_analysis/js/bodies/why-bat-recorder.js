Scene.register('why-bat-recorder', (() => {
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

    // Begin outside the flight corridor, cross it in two seconds, then leave it
    // empty briefly before the next schematic pass. This is a drawing loop
    // and does not display a recording or attach a frequency to the wingbeat.
    const pass = mod(t, 2.55);
    const fraction = clamp(pass / 2);
    const x = 1020 + 605 * fraction;
    const y = 395 + 36 * Math.sin(Math.PI * fraction) - 23 * fraction;
    translate('flight', x, y);
    const fadeIn = smooth(pass / 0.25);
    const fadeOut = smooth((2.03 - pass) / 0.25);
    opacity('flight', fadeIn * fadeOut);

    // Foreshorten the membranes as they turn edge-on at mid-stroke. The
    // hinge positions stay fixed under the shoulders and move with the bat.
    const rhythm = 2 * Math.PI * t / 1.26;
    const stroke = Math.sin(rhythm);
    const membrane = 0.68 + 0.30 * Math.abs(Math.sin(rhythm));
    const left = 'translate(-16 0) rotate(' + (stroke * 34).toFixed(2)
      + ') scale(1 ' + membrane.toFixed(3) + ')';
    const right = 'translate(16 0) scale(-1 1) rotate('
      + (Math.sin(rhythm + 0.19) * 34).toFixed(2) + ') scale(1 ' + membrane.toFixed(3) + ')';
    set('wing-left', 'transform', left);
    set('wing-right', 'transform', right);

    // The printed setting departs intact from the guideline sheet.
    // Dock at the equipment's lower edge, clear of the screen and latch.
    // The blank holder on the report remains visible and keeps its place.
    layer('guide', 2, elapsed);
    layer('rate', 2, elapsed);
    const passWhenStepped = mod(api.stepStarted ?? 0, 2.55);
    const untilClear = Math.max(0, 1.78 - passWhenStepped);
    const handoffTime = Math.max(0, elapsed - untilClear + 0.25);
    // Follow a rising arc through the gap between the report and the mount.
    // End over the lower recorder face, below the display, with the tag still
    // readable throughout step three. The bracket has its own clear lane.
    const dock = prior >= 2 ? 1 : smooth(handoffTime / 0.91);
    const lift = 56 * Math.sin(Math.PI * dock);
    translate('rate', 317 * dock, -55 * dock - lift);

    // The bracket is qualitative. It has no ruler, tick values, frequency
    // estimate, recorded wingbeat, or shaded signal area. It grows only once.
    layer('range', 3, elapsed);
    // A direct jump to the last step has a complete predecessor state.
    // During a normal transition, the new bracket grows from the lower cap
    // while the rate tag, document, and instrument hold their final positions.
    const extent = prior >= 3 ? 1 : smooth((elapsed - 0.2) / 1.06);
    // Draw from the lower cap through the upright to the upper cap.
    // The arrowhead is kept hidden while the line is still below it.
    set('bracket', 'stroke-dasharray', extent.toFixed(3) + ' 1');
    opacity('arrow', smooth((extent - 0.8) / 0.2));

  }

  return {
    setup(api) {
      const names = [
        "flight",
        "wing-left",
        "wing-right",
        "guide",
        "rate",
        "range",
        "bracket",
        "arrow"
      ];
      parts = Object.fromEntries(names.map((name) => [
        name,
        api.slide.querySelector('#why-bat-recorder-' + name),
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
