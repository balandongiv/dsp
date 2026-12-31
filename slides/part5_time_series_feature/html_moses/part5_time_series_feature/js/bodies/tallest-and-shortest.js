(() => {
  const prefix = '#tallest-and-shortest-';
  const roofY = 300;
  const deckY = 662;
  const travel = 112;
  const topCable = 314;
  const cableEnd = 548;
  const counterCable = 311;
  const counterEnd = 629;
  const drumRadius = 23;
  const rulerStart = 1405;
  const rulerSections = 6;

  let parts;
  let activeStep;
  let stepMark;
  let carriedDistance;
  let previousFrame;

  // Distance is measured along the guide rail in slide pixels. The same distance
  // must pass over the pulley on either side of the cable, so the counterweight
  // position, the visible links and the drum rotation share this input.
  const speed = 61;
  const endpointPause = 0.33;
  const downTime = travel / speed;
  const cycle = 2 * (downTime + endpointPause);

  function distanceOnLoop(seconds, downFirst) {
    const phase = seconds % cycle;
    let distance;
    if (phase < downTime) {
      distance = phase * speed;
    } else if (phase < downTime + endpointPause) {
      distance = travel;
    } else if (phase < 2 * downTime + endpointPause) {
      distance = travel - (phase - downTime - endpointPause) * speed;
    } else {
      distance = 0;
    }
    return downFirst ? distance : travel - distance;
  }

  function distanceAt(age) {
    // A keypress while the lift is moving changes its direction from the last
    // displayed position. A direct jump to the second step starts at the lower
    // stop, the same pose that the first demonstration arrives at.
    const downFirst = activeStep < 2;
    const initialTravel = downFirst ? travel - carriedDistance : carriedDistance;
    const initialTime = initialTravel / speed;
    if (age < initialTime) {
      return carriedDistance + (downFirst ? 1 : -1) * speed * age;
    }
    if (age < initialTime + endpointPause) {
      return downFirst ? travel : 0;
    }
    return distanceOnLoop(age - initialTime - endpointPause, !downFirst);
  }

  function setCable(cable, links, x, top, bottom, payout) {
    const path = 'M' + x + ' ' + top + ' V' + bottom;
    cable.setAttribute('d', path);
    links.setAttribute('d', path);
    links.setAttribute('stroke-dashoffset', -payout);
  }

  function ruler(bottom) {
    // Folding rule: the same six leaves open at their pins; changing the extent
    // only changes the tilt of each leaf. Its physical ends track the fixed roof
    // and the moving tread. Tick marks are perpendicular to their own leaf.
    const pitch = (bottom - roofY) / rulerSections;
    const leafLength = 81;
    const throwX = Math.sqrt(Math.max(0, leafLength ** 2 - pitch ** 2));
    let leaves = '';
    let graduations = '';

    for (let i = 0; i <= rulerSections; i++) {
      const x = rulerStart + (i % 2) * throwX;
      const y = roofY + i * pitch;
      leaves += (i === 0 ? 'M' : 'L') + x + ' ' + y + ' ';
      parts.pins[i].setAttribute('cx', x);
      parts.pins[i].setAttribute('cy', y);

      if (i < rulerSections) {
        const dx = (i % 2 ? -1 : 1) * throwX;
        const edgeX = -pitch / leafLength;
        const edgeY = dx / leafLength;
        for (let j = 1; j < 7; j++) {
          const tickX = x + dx * j / 7;
          const tickY = y + pitch * j / 7;
          const length = j === 3 ? 8 : 5;
          graduations += 'M' + tickX + ' ' + tickY + ' l' + edgeX * length + ' ' + edgeY * length + ' ';
        }
      }
    }

    parts.foldingRuler.setAttribute('d', leaves.trim());
    parts.rulerTicks.setAttribute('d', graduations.trim());
    parts.spanFoot.setAttribute('d', 'M1168 ' + bottom + ' H' + rulerStart);
    // The plate follows the marked endpoint while remaining below it and within
    // the scene.  The worker stands far enough away that the plate stays legible.
    parts.platformLabel.setAttribute('transform', 'translate(0 ' + (bottom - deckY - 7) + ')');
  }

  Scene.register('tallest-and-shortest', {
    setup(api) {
      const get = (suffix) => api.slide.querySelector(prefix + suffix);
      parts = {
        lowDeck: get('lowest-deck'),
        counter: get('counterweight'),
        liftChain: get('lift-chain'),
        liftLinks: get('lift-links'),
        counterChain: get('counter-chain'),
        counterLinks: get('counter-links'),
        drum: get('lift-drum'),
        returnSheave: get('return-sheave'),
        foldingRuler: get('folded-ruler'),
        rulerTicks: get('ruler-ticks'),
        spanFoot: get('span-foot'),
        platformLabel: get('platform-label'),
        worker: get('waiter-upper'),
        pins: Array.from({ length: rulerSections + 1 }, (_, i) => get('ruler-pin-' + i)),
      };
      activeStep = 0;
      stepMark = 0;
      carriedDistance = 0;
      previousFrame = null;
    },

    step(n, api) {
      if (n === activeStep) {
        return;
      }
      if (n < 1) {
        carriedDistance = 0;
      } else if (activeStep > 0 && previousFrame !== null) {
        carriedDistance = previousFrame;
      } else {
        carriedDistance = n >= 2 ? travel : 0;
      }
      activeStep = n;
      stepMark = api.stepStarted;
    },

    draw(api, t) {
      const age = Math.max(0, t - stepMark);
      const payout = activeStep > 0 ? distanceAt(age) : 0;
      const angle = payout * 180 / (Math.PI * drumRadius);
      const bottom = deckY + payout;

      parts.lowDeck.setAttribute('transform', 'translate(0 ' + bottom + ')');
      parts.counter.setAttribute('transform', 'translate(0 ' + -payout + ')');
      setCable(parts.liftChain, parts.liftLinks, 991, topCable, cableEnd + payout, payout);
      setCable(parts.counterChain, parts.counterLinks, 1240, counterCable, counterEnd - payout, -payout);
      parts.drum.setAttribute('transform', 'rotate(' + angle + ' 1014 311)');
      parts.returnSheave.setAttribute('transform', 'rotate(' + -angle * 1.43 + ' 1225 319)');
      ruler(bottom);

      // Small breathing and weight shift around the worker's belt, with both
      // boots grounded. The cycle continues independently of the hoist.
      const lean = 0.76 * Math.sin(t * 1.68) + 0.41 * Math.sin(t * 0.73);
      parts.worker.setAttribute('transform', 'translate(52 0) rotate(' + lean + ' 1691 684)');
      previousFrame = payout;
    },

    dispose() {
      parts = null;
      previousFrame = null;
    },
  });
})();
