Scene.register('photo-shutter', (() => {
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

    // A full clockwise turn depicts one second of capture in two screen seconds.
    // Capture the half-open interval: the starting orientation is sampled once.
    // The next turn starts there again, without a redundant end photograph.
    const duration = 2;
    const phase = mod(t, duration);
    rotate('marker', phase * 360 / duration, 960, 338);

    const shutters = [
      { side: 'slow', count: 4 },
      { side: 'fast', count: 12 },
    ];

    const final = current >= 2;
    // When stepping forward mid-turn, finish that exposure before developing
    // the comparison. A jump straight to the end shows both complete strips.
    const toEnd = mod(-(api.stepStarted ?? 0), duration);
    const finishAt = prior >= 2 ? 0 : toEnd;
    const develop = prior >= 2 ? 1 : smooth((elapsed - finishAt) / 0.58);
    const ready = final && elapsed >= finishAt;
    visible('film-rows', ready);
    if (ready) {
      translate('film-rows', 0, 12 - 5 * (1 - develop));
      opacity('film-rows', develop);
    }

    for (const { side, count } of shutters) {
      const exposureRate = count / duration;
      const last = Math.min(count - 1, Math.floor(phase * exposureRate));
      const sinceExposure = phase - last / exposureRate;
      const nextExposure = 1 / exposureRate - sinceExposure;
      const open = Math.max(
        1 - smooth(sinceExposure / 0.09),
        1 - smooth(nextExposure / 0.035),
      );

      // A brief iris movement precedes each flash. The flash is centred in
      // the cutaway, timed to the fixed marker position stored in the cell.
      const bladeTurn = 'rotate(' + (open * 29).toFixed(2) + ' 433 443)';
      set(side + '-blades', 'transform', bladeTurn);
      const iris = 8 + open * 10;
      set(side + '-flash', 'r', iris.toFixed(2));
      opacity(side + '-flash', 1 - smooth(sinceExposure / 0.081));

      // Perforations advance through the camera guide when the shutter fires.
      // After the comparison develops, the complete takeaway stays visible
      // and the cameras continue to demonstrate their own shutter rhythms.
      const filmAdvance = (last + smooth(sinceExposure / 0.10)) * 12;
      set(side + '-feed', 'stroke-dashoffset', (-filmAdvance).toFixed(2));
      for (let i = 0; i < count; i += 1) {
        visible(side + '-mini-' + i, ready || i <= last);
        visible(side + '-cell-' + i, ready);
      }
    }

  }

  return {
    setup(api) {
      const names = [
        "film-rows",
        "marker",
        "slow-blades",
        "fast-blades",
        "slow-feed",
        "fast-feed",
        "slow-flash",
        "fast-flash",
        "slow-mini-0",
        "slow-cell-0",
        "slow-mini-1",
        "slow-cell-1",
        "slow-mini-2",
        "slow-cell-2",
        "slow-mini-3",
        "slow-cell-3",
        "fast-mini-0",
        "fast-cell-0",
        "fast-mini-1",
        "fast-cell-1",
        "fast-mini-2",
        "fast-cell-2",
        "fast-mini-3",
        "fast-cell-3",
        "fast-mini-4",
        "fast-cell-4",
        "fast-mini-5",
        "fast-cell-5",
        "fast-mini-6",
        "fast-cell-6",
        "fast-mini-7",
        "fast-cell-7",
        "fast-mini-8",
        "fast-cell-8",
        "fast-mini-9",
        "fast-cell-9",
        "fast-mini-10",
        "fast-cell-10",
        "fast-mini-11",
        "fast-cell-11"
      ];
      parts = Object.fromEntries(names.map((name) => [
        name,
        api.slide.querySelector('#photo-shutter-' + name),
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
