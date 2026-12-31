Scene.register('coherent-claps', (() => {
  const waveLength = 0.5;
  const blueClap = 0.2;
  const stampTarget = 476;
  const base = 553;
  const blues = [230, 370, 510, 650, 790];
  const greys = [1130, 1270, 1410, 1550, 1690];
  const greySlots = [1162, 1303, 1444, 1585, 1726];
  const headOffset = [0, 1, 5, -3, 3];
  const greyDelays = [0.04, 0.32, 0.17, 0.4, 0.25];
  const blueTravel = [0.31, 0.28, 0.25, 0.29, 0.33];
  const greyTravel = [0.28, 0.26, 0.32, 0.27, 0.29];
  const greyPattern = [[0, 2, 1, 4, 2], [3, 0, 4, 0, 2], [2, 4, 1, 2, 3], [0, 0, 2, 3, 1], [4, 2, 1, 0, 2]];
  const greyTotals = [6, 4, 8, 3, 4];
  let piles;
  let parts;
  let currentStep = 1;

  const clamp = value => Math.min(1, Math.max(0, value));
  const smooth = value => {
    const position = clamp(value);
    return position * position * (3 - 2 * position);
  };
  function opacity(element, value) {
    const next = String(value);
    if (element.getAttribute('opacity') !== next) {
      element.setAttribute('opacity', next);
    }
  }

  function clapPhase(time, delay) {
    const offset = time - delay;
    return offset - Math.round(offset / waveLength) * waveLength;
  }

  function bendArm(fan, side, timeFromContact) {
    const sign = side === 0 ? -1 : 1;
    const spread = smooth(Math.abs(timeFromContact) / 0.207);
    const shoulderX = sign * 34;
    const elbowX = sign * (42 + spread * 9);
    const elbowY = 40 + spread * 5;
    const handX = sign * (8 + spread * 33);
    const handY = 11 + spread * 15;
    const curve = 'M' + shoulderX + ' 15 Q' + elbowX + ' ' + (elbowY - 8) + ' ' +
      elbowX + ' ' + elbowY + ' Q' + elbowX + ' ' + (elbowY + 8) + ' ' + handX + ' ' + handY;
    const arm = fan.arms[side];

    arm.children[0].setAttribute('d', curve);
    arm.children[1].setAttribute('d', curve);
    const tilt = sign * -19 * (1 - spread);
    const palm = side === 0 ? ' scale(-1 1)' : '';
    arm.children[2].setAttribute('transform', 'translate(' + handX + ' ' + handY + ') rotate(' + tilt + ')' + palm);
  }

  function drawFan(fan, phase, time) {
    bendArm(fan, 0, phase);
    bendArm(fan, 1, phase);
    const breath = 0.9 * Math.sin(2 * time + 0.7 * fan.index);
    fan.head.setAttribute('transform', 'translate(0 ' + breath + ')');
  }

  function pileHeight(count, limit, spread) {
    return limit * (1 - Math.exp(-Math.max(0, count) / spread));
  }

  function drawPile(pile, count, height) {
    // As the stack grows, more edges fit into its height. Once it fills the
    // rail, the top compresses on landing, so continued arrivals stay visible.
    const shown = Math.min(pile.children.length, count);
    const key = shown + ':' + Math.round(height * 4);
    if (piles.get(pile) === key) return;
    piles.set(pile, key);
    opacity(pile, count ? 1 : 0);
    for (let i = 0; i < pile.children.length; i++) {
      const layer = pile.children[i];
      if (i >= shown) {
        opacity(layer, 0);
        continue;
      }
      const pitch = height / shown;
      layer.setAttribute('y', base - (i + 1) * pitch);
      layer.setAttribute('height', Math.max(2.2, Math.min(5.8, pitch)));
      opacity(layer, 1);
    }
  }

  function fly(stamp, x, y, target, height, age, duration) {
    if (age < 0 || age >= duration) {
      opacity(stamp, 0);
      return;
    }
    const p = age / duration;
    const cx = x + (target - x) * smooth(p);
    const cy = y + (base - height - y) * p - 48 * Math.sin(p * Math.PI);
    const angle = Math.atan2(target - x, y - base) * 28 * (1 - p);
    stamp.setAttribute('transform', 'translate(' + cx + ' ' + cy + ') rotate(' + angle + ')');
    opacity(stamp, smooth(p / 0.12));
  }

  function drawBlue(time) {
    const launchIndex = Math.floor((time - blueClap) / waveLength);
    const sinceLaunch = time - blueClap - launchIndex * waveLength;
    let count = 5 * Math.max(0, launchIndex);
    let contact = 0;

    for (let i = 0; i < blues.length; i++) {
      const flightTime = blueTravel[i];
      const hasLanded = launchIndex >= 0 && sinceLaunch >= flightTime;
      if (hasLanded) {
        count++;
        contact = Math.max(contact, 1 - clamp((sinceLaunch - flightTime) / 0.12));
      }
      const height = pileHeight(count, 74, 21);
      const flyAge = launchIndex >= 0 ? sinceLaunch : -1;
      fly(parts.fans[i].stamp, blues[i], 695 + headOffset[i], stampTarget, height, flyAge, flightTime);
      drawFan(parts.fans[i], clapPhase(time, blueClap), time);
    }

    const stackHeight = pileHeight(count, 74, 21);
    drawPile(parts.blue, count, stackHeight - contact * 2);
    const ring = parts.blueImpact;
    ring.setAttribute('transform', 'translate(0 ' + -stackHeight + ')');
    opacity(ring, contact * 0.82);
  }

  function drawGrey(time, age) {
    const latestWave = Math.floor(age / waveLength);
    const clearedWaves = Math.max(0, latestWave - 1);
    const cycles = Math.floor(clearedWaves / greyPattern.length);
    const count = greyTotals.map(total => cycles * total);
    for (let i = 0; i < clearedWaves % greyPattern.length; i++) {
      for (const target of greyPattern[i]) count[target]++;
    }
    const contacts = Array(greySlots.length).fill(0);

    // Every completed wave sends marks to several positions. Inspect only
    // the current wave and its predecessor, since the other marks have landed.
    for (let wave = clearedWaves; wave <= latestWave; wave++) {
      for (let i = 0; i < greys.length; i++) {
        const launch = wave * waveLength + greyDelays[i];
        const target = greyPattern[wave % greyPattern.length][i];
        const landing = launch + greyTravel[i];
        const fan = parts.fans[i + blues.length];

        if (age >= landing) {
          count[target]++;
          contacts[target] = Math.max(contacts[target], 1 - clamp((age - landing) / 0.12));
        }
        if (age >= launch) {
          const height = pileHeight(count[target], 30, 12);
          fly(fan.stamp, greys[i], 695 + headOffset[i], greySlots[target], height, age - launch, greyTravel[i]);
        }
      }
    }

    for (let i = 0; i < greys.length; i++) {
      const height = pileHeight(count[i], 30, 12);
      drawFan(parts.fans[i + blues.length], clapPhase(age, greyDelays[i]), time);
      drawPile(parts.greys[i], count[i], height - contacts[i]);
      parts.greyRings[i].setAttribute('transform', 'translate(0 ' + -height + ')');
      opacity(parts.greyRings[i], 0.8 * contacts[i]);
    }
  }

  return {
    setup(api) {
      const find = name => api.slide.querySelector('#coherent-claps-' + name);
      parts = {
        blue: find('blue-stack'),
        blueImpact: find('blue-impact'),
        greyLabel: find('grey-label'),
        greyStacks: find('grey-stacks'),
        greyImpacts: find('grey-impacts'),
        greys: greySlots.map((x, index) => find('grey-stack-' + index)),
        greyRings: greySlots.map((x, index) => find('grey-impact-' + index)),
        fans: Array.from({ length: 10 }, (_, index) => ({
          index,
          arms: [find('arm-' + index + '-0'), find('arm-' + index + '-1')],
          head: find('fan-' + index + '-head'),
          stamp: find('flying-stamp-' + index)
        }))
      };
      piles = new WeakMap();
      currentStep = 1;
    },

    step(n) {
      currentStep = n;
    },

    draw(api, time) {
      const age = Math.max(0, time - (api.stepStarted ?? 0));
      const includesGrey = currentStep >= 2;
      opacity(parts.greyLabel, includesGrey ? smooth(age / 0.25) : 0);
      opacity(parts.greyStacks, includesGrey ? 1 : 0);
      opacity(parts.greyImpacts, includesGrey ? 1 : 0);
      drawBlue(time);

      if (includesGrey) {
        for (const fan of parts.fans.slice(blues.length)) {
          opacity(fan.stamp, 0);
        }
        drawGrey(time, age);
      } else {
        for (const fan of parts.fans.slice(blues.length)) {
          opacity(fan.stamp, 0);
          drawFan(fan, 0.24, time);
        }
      }
    },

    dispose() {
      parts = null;
      piles = null;
    }
  };
})());
