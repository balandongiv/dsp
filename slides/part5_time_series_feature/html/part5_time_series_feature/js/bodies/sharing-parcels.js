Scene.register('sharing-parcels', (() => {
  const LEFT_BASE = 731;
  const RIGHT_BASE = 730;
  const BLOCK = 70;
  const GIVE_BEAT = 0.76;
  const FIRST_MOVE = 0.18;
  const SORT_SECONDS = 2.4;
  const PRESENT_SECONDS = 0.75;
  const leftXs = [213, 431, 632, 836];

  // Use only the four top blocks from the stack of seven.
  // Each arriving block rests on the current recipient's top face.
  const transfers = [
    { level: 6, recipient: 1, landing: 1 },
    { level: 5, recipient: 3, landing: 1 },
    { level: 4, recipient: 1, landing: 2 },
    { level: 3, recipient: 3, landing: 2 },
  ];

  // Roll the stack of three behind the short stacks while they fill the
  // vacated slots. The depth cue comes from two parallel tabletop lanes.
  const sorting = [
    { start: 1091, end: 1478, delay: 0.06, lane: -59 },
    { start: 1259, end: 1106, delay: 0.22, lane: 0 },
    { start: 1440, end: 1292, delay: 0.46, lane: 0 },
    { start: 1706, end: 1745, delay: 0.52, lane: 0 },
  ];

  let parts;
  let stage = 1;
  let knownStepStart = 0;
  let elapsedAtChange = 0;
  let lastTime = 0;

  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function mix(from, to, ratio) {
    return from + (to - from) * ratio;
  }

  function easing(value) {
    const u = clamp(value);
    return u * u * (3 - 2 * u);
  }

  function translate(element, x, y) {
    element.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')');
  }

  function setOpacity(part, value) {
    part.setAttribute('opacity', value.toFixed(3));
  }

  function drawShares(elapsed) {
    for (const [index, move] of transfers.entries()) {
      const progress = clamp((elapsed - FIRST_MOVE - index * GIVE_BEAT) / GIVE_BEAT);
      const sourceY = LEFT_BASE - (1 + move.level) * BLOCK;
      const targetY = LEFT_BASE - (1 + move.landing) * BLOCK;
      const travel = easing(progress);
      const x = mix(leftXs[0], leftXs[move.recipient], travel);
      const lift = (54 + 12 * index) * Math.sin(Math.PI * progress);
      const y = Math.max(238, mix(sourceY, targetY, travel) - lift);

      // Keep the uppermost departing block in front of the donor.
      // There is a single DOM element for each block throughout.
      translate(parts.blocks[index], x, y);
    }
  }

  function drawSorting(elapsed, presenting) {
    for (const [index, route] of sorting.entries()) {
      const rolling = clamp((elapsed - route.delay) / (SORT_SECONDS - route.delay));
      const across = easing(rolling);
      const depth = route.lane * Math.sin(Math.PI * rolling);
      const isMiddle = index === 0 || index === 2;
      const inward = index === 0 ? -22 : 22;
      const x = mix(route.start, route.end, across) + (isMiddle ? inward * presenting : 0);
      const y = RIGHT_BASE + depth + (isMiddle ? 5 * presenting : 0);
      translate(parts.trolleys[index], x, y);
      const turn = (x - route.start) * 180 / (Math.PI * 8);
      for (const [wheel, offset] of parts.wheels[index].entries()) {
        offset.setAttribute('transform', 'translate(' + (wheel === 0 ? -30 : 30)
          + ' 9) rotate(' + turn.toFixed(2) + ')');
      }
    }
  }

  function drawChildren(t, elapsed) {
    for (const [index, child] of parts.children.entries()) {
      const respiration = Math.sin(t * (1.4 + 0.19 * index) + 0.9 * index);
      const wrist = 1.8 * Math.sin(1.06 * t + index);
      const lifting = index < 2 && elapsed < FIRST_MOVE + GIVE_BEAT * 4;
      const gesture = lifting ? (index === 0 ? -5 : 4) * Math.sin(elapsed * Math.PI / GIVE_BEAT) : 0;
      translate(child.body, 0, -1.7 * respiration);
      child.arm.setAttribute('transform', 'rotate(' + (wrist + gesture).toFixed(2) + ' 64 177)');
    }
  }

  return {
    setup(api) {
      const find = name => api.slide.querySelector('#sharing-parcels-' + name);
      parts = {
        blocks: transfers.map(move => find('left-0-' + move.level)),
        trolleys: sorting.map((_, index) => find('right-stack-' + index)),
        wheels: sorting.map((_, index) => [find('wheel-' + index + '-0'), find('wheel-' + index + '-1')]),
        children: ['a', 'b', 'c', 'd'].map(name => ({ body: find('breath-' + name), arm: find('reach-' + name) })),
        even: find('even-focus'),
        middle: find('middle-focus'),
      };
      lastTime = 0;
      stage = 1;
      knownStepStart = 0;
      elapsedAtChange = 0;
    },

    step(n, api) {
      const next = Math.max(1, Math.min(2, n));
      if (next === stage) return;
      stage = next;
      elapsedAtChange += Math.max(0, lastTime - knownStepStart);
      knownStepStart = api.stepStarted ?? lastTime;
    },

    draw(api, t) {
      if (!parts) return;
      lastTime = t;
      const timeOnStep = Math.max(0, t - (api.stepStarted ?? 0));
      const elapsed = stage === 1 ? timeOnStep : elapsedAtChange + timeOnStep;
      const allShared = FIRST_MOVE + GIVE_BEAT * transfers.length;
      const finished = Math.max(allShared, SORT_SECONDS);
      const selection = stage === 2 ? easing((elapsed - finished) / PRESENT_SECONDS) : 0;
      drawShares(elapsed);
      drawSorting(elapsed, selection);
      drawChildren(t, elapsed);
      setOpacity(parts.even, selection);
      setOpacity(parts.middle, selection);
    },

    dispose() {
      parts = null;
    },
  };
})());
