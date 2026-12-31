Scene.register('reverse-delivery', (() => {
  const rows = ['upper', 'lower'];
  const slots = [722, 1055];
  const shelves = [1560, 1700];
  const deliveryDuration = 0.94;
  const interval = 1;
  const unloadingEnd = 0.32 + interval + deliveryDuration;
  const sortingStart = unloadingEnd + 0.32;
  const sortingDuration = 1.52;
  let parts;
  let stage;
  let previousTime;
  let upperStart;
  let lowerStart;

  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function ease(value) {
    const u = clamp(value);
    return u * u * (3 - 2 * u);
  }

  function mix(a, b, u) {
    return a + (b - a) * u;
  }

  function translate(name, x, y) {
    parts[name].setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')');
  }

  function opacity(name, amount) {
    parts[name].setAttribute('opacity', amount);
  }

  // Each crate starts inside the load bay. The base follows the
  // descending ramp and then stays flush on the roller conveyor.
  function unload(index, elapsed) {
    const u = clamp((elapsed - 0.32 - index * interval) / deliveryDuration);
    const x = mix(395, slots[index], ease(u));
    const ramp = clamp((x - 490) / 133);
    const y = 420 + 36 * ramp;
    return { x, y, visible: clamp(u * 9) };
  }

  // Route the two colours to the same shelves in both rows. A lift
  // over the other crate allows the lower pair to exchange places.
  // During the lift the path stays in the open space above the slots.
  function stock(row, index, elapsed) {
    const order = row === 'upper' ? index : 1 - index;
    const u = clamp((elapsed - sortingStart) / sortingDuration);
    const x = mix(slots[index], shelves[order], ease((u - 0.18) / 0.64));
    const raised = index === 0;
    const rise = raised ? 113 * ease(u * 4) * ease((1 - u) * 5) : 0;
    return { x, y: 456 - rise, visible: 1 };
  }

  function moveCrates(row, time, sortingTime) {
    for (let index = 0; index < 2; index++) {
      const name = row + '-crate' + index;
      const position = sortingTime >= sortingStart
        ? stock(row, index, sortingTime)
        : unload(index, time);
      translate(name, position.x, position.y);
      opacity(name, position.visible);
    }
  }

  function tick(row, index, time) {
    const arrival = 0.32 + index * interval + deliveryDuration;
    const progress = clamp((time - arrival) / 0.2);
    const y = 390 + 24 * index;
    const x = 1262;
    const peak = Math.min(1, progress * 3);
    const tail = clamp((progress - 1 / 3) * 1.5);
    const bend = y + 6;
    const tip = mix(bend, y - 9, tail);
    const line = 'M' + x + ' ' + y + 'l' + 5 * peak + ' ' + 6 * peak;
    const end = 'L' + (x + 5 + 12 * tail) + ' ' + tip;
    parts[row + '-tick' + index].setAttribute('d', progress ? line + end : '');
  }

  function keeper(row, time, t) {
    tick(row, 0, time);
    tick(row, 1, time);
    const first = clamp((time - 0.32 - deliveryDuration) / 0.28);
    const second = clamp((time - unloadingEnd) / 0.28);
    const checking = Math.sin(first * Math.PI) + Math.sin(second * Math.PI);
    const shift = 24 * smoothSecond(time);
    const breath = Math.sin(t * 1.7 + (row === 'lower' ? 1.3 : 0));
    const handX = 3 * checking;
    const handY = shift + 3 * checking + 0.6 * breath;
    translate(row + '-hand', handX, handY);
    const tilt = 6 * checking + 2 * breath;
    parts[row + '-head'].setAttribute('transform', 'rotate(' + tilt + ' 1331 345)');
  }

  function smoothSecond(time) {
    return ease((time - 1.67) / 0.42);
  }

  function wheels(row, elapsed) {
    // A short approach brings the van to rest before unloading.
    const stop = ease(elapsed / 0.32);
    const distance = 28 * (stop - 1);
    for (const part of ['van', 'driver', 'wheels']) {
      translate(row + '-' + part, distance, 0);
    }
    for (let index = 0; index < 2; index++) {
      const x = 188 + 230 * index;
      const rotation = distance * 180 / (34 * Math.PI);
      parts[row + '-hub' + index].setAttribute('transform',
        'rotate(' + rotation + ' ' + x + ' 456)');
    }
  }

  return {
    setup(api) {
      parts = { inventory: api.slide.querySelector('#reverse-delivery-inventory') };
      for (const row of rows) {
        const names = ['van', 'driver', 'wheels', 'hub0', 'hub1', 'crate0', 'crate1',
          'tick0', 'tick1', 'head', 'hand', 'ramp', 'rack', 'slots'];
        for (const suffix of names) {
          const key = row + '-' + suffix;
          parts[key] = api.slide.querySelector('#reverse-delivery-' + key);
        }
      }
      stage = 1;
      previousTime = 0;
      upperStart = 0;
      lowerStart = 0;
    },
    step(n, api) {
      const started = api.stepStarted;
      if (n === 1) {
        upperStart = started;
      } else {
        // Finish the first row even when the next key is pressed early.
        // A direct jump also starts with the upper delivery in its slots.
        const remain = stage === 1 ? Math.max(0, unloadingEnd - previousTime) : 0;
        lowerStart = started + remain;
        if (!previousTime) {
          upperStart = started - unloadingEnd;
          lowerStart = started;
        }
      }
      stage = n;
    },
    draw(api, t) {
      const upperTime = Math.max(0, t - upperStart);
      const lowerTime = Math.max(0, t - lowerStart);
      const sorting = stage === 2 ? lowerTime : 0;
      previousTime = upperTime;
      opacity('inventory', stage === 2 ? ease((lowerTime - unloadingEnd) / 0.32) : 0);
      for (const row of rows) {
        const elapsed = row === 'upper' ? upperTime : lowerTime;
        const active = row === 'upper' || stage === 2;
        const time = active ? elapsed : -1;
        wheels(row, active ? elapsed : 0);
        keeper(row, time, t);
        moveCrates(row, time, sorting);
        const reveal = stage === 2 ? ease((lowerTime - unloadingEnd) / 0.32) : 0;
        opacity(row + '-rack', reveal);
        opacity(row + '-slots', active ? 1 : 0);
      }
    },
    dispose() {
      parts = null;
    }
  };
})());
