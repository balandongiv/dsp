Scene.register('drum-orders', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const q = (id) => api.slide.querySelector('#drum-orders-' + id);
    const el = (tag, attrs) => {
      const node = document.createElementNS(NS, tag);
      for (const k in attrs) node.setAttribute(k, attrs[k]);
      return node;
    };

    this.stepNum = 1;
    this.BEAT = 1.05;
    this.HIT_PHASE = 0.80;
    this.SLOT_W = 76;
    this.PENNANT_H = { 1: 22, 2: 42, 3: 62 };
    this.ANGLES = { 1: 14.8, 2: 35.5, 3: 65.0 };
    this.RIGHT_PERMS = [
      [2, 3, 1],
      [3, 1, 2],
      [1, 3, 2],
      [3, 2, 1],
      [2, 1, 3],
    ];

    this.nodes = {
      leftStick: q('left-stick'),
      rightStick: q('right-stick'),
      leftGearBig: q('left-gear-big'),
      rightGearBig: q('right-gear-big'),
      leftGearSmall: q('left-gear-small'),
      rightGearSmall: q('right-gear-small'),
      leftFlywheel: q('left-flywheel'),
      rightFlywheel: q('right-flywheel'),
      leftKeyBow: q('left-key-bow'),
      rightKeyBow: q('right-key-bow'),
      leftCam: q('left-cam-assembly'),
      rightCam: q('right-cam-assembly'),
      leftPushrod: q('left-pushrod'),
      rightPushrod: q('right-pushrod'),
      leftCamRoller: q('left-cam-roller'),
      rightCamRoller: q('right-cam-roller'),
      rightSelector: q('right-selector'),
      leftHead: q('left-head'),
      rightHead: q('right-head'),
      leftRipple1: q('left-ripple-1'),
      leftRipple2: q('left-ripple-2'),
      rightRipple1: q('right-ripple-1'),
      rightRipple2: q('right-ripple-2'),
      leftPulleyA: q('left-pulley-a'),
      leftPulleyB: q('left-pulley-b'),
      rightPulleyA: q('right-pulley-a'),
      rightPulleyB: q('right-pulley-b'),
      leftDots: [null, q('left-dot-1'), q('left-dot-2'), q('left-dot-3')],
      rightDots: [null, q('right-dot-1'), q('right-dot-2'), q('right-dot-3')],
      leftBracketsGroup: q('left-brackets'),
      rightBracketsGroup: q('right-brackets'),
      leftLampLens: q('left-lamp-lens'),
      rightLampLens: q('right-lamp-lens'),
      leftCurtain: q('left-curtain'),
      rightCurtain: q('right-curtain'),
    };

    const buildPennants = (container) => {
      container.replaceChildren();
      const slots = [];
      for (let i = 0; i < 8; i++) {
        const g = el('g', {});
        const clip = el('rect', {
          x: '-4', y: '-3', width: '8', height: '7', rx: '2',
          fill: 'var(--sk-navy)',
        });
        const flag = el('polygon', {
          points: '-15,3 15,3 0,42',
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '3',
          'stroke-linejoin': 'round',
        });
        const stripe = el('line', {
          x1: '-7', y1: '10', x2: '7', y2: '10',
          stroke: 'var(--sk-pale)',
          'stroke-width': '2.5',
          'stroke-linecap': 'round',
        });
        const bead = el('circle', {
          cx: '38', cy: '0', r: '5',
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.5',
          opacity: '0',
        });
        g.appendChild(flag);
        g.appendChild(stripe);
        g.appendChild(clip);
        g.appendChild(bead);
        container.appendChild(g);
        slots.push({ g, flag, stripe, bead });
      }
      return slots;
    };

    const buildBrackets = (container) => {
      container.replaceChildren();
      const brackets = [];
      for (let i = 0; i < 3; i++) {
        const path = el('path', {
          d: 'M-96,512 L-96,518 L96,518 L96,512',
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': '3.5',
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        });
        container.appendChild(path);
        brackets.push(path);
      }
      return brackets;
    };

    this.leftPennants = buildPennants(q('left-pennants'));
    this.rightPennants = buildPennants(q('right-pennants'));
    this.leftBrackets = buildBrackets(this.nodes.leftBracketsGroup);
    this.rightBrackets = buildBrackets(this.nodes.rightBracketsGroup);
  },

  step(n, api) {
    this.stepNum = n;
  },

  leftStrength(idx) {
    const m = ((idx % 3) + 3) % 3;
    return m + 1;
  },

  rightStrength(idx) {
    const g = Math.floor(idx / 3);
    const m = ((idx % 3) + 3) % 3;
    const p = ((g % this.RIGHT_PERMS.length) + this.RIGHT_PERMS.length) % this.RIGHT_PERMS.length;
    return this.RIGHT_PERMS[p][m];
  },

  stickProfile(phase) {
    if (phase < 0.56) {
      const u = phase / 0.56;
      return 0.5 - 0.5 * Math.cos(Math.PI * u);
    }
    if (phase < 0.70) {
      const u = (phase - 0.56) / 0.14;
      return 1 - 0.02 * Math.sin(Math.PI * u);
    }
    if (phase < 0.80) {
      const u = (phase - 0.70) / 0.10;
      return 1 - u * u;
    }
    if (phase < 0.94) {
      const u = (phase - 0.80) / 0.14;
      return 0.18 * Math.sin(Math.PI * u) * (1 - 0.45 * u);
    }
    return 0;
  },

  draw(api, t, dt) {
    const n = this.nodes;
    const BEAT = this.BEAT;
    const HIT = this.HIT_PHASE;
    const OFFSET = 60;

    const beatFloat = t / BEAT;
    const beatIdx = Math.floor(beatFloat) + OFFSET;
    const phase = beatFloat - Math.floor(beatFloat);

    const lStr = this.leftStrength(beatIdx);
    const rStr = this.rightStrength(beatIdx);
    const prof = this.stickProfile(phase);

    const lAngle = -this.ANGLES[lStr] * prof;
    const rAngle = this.ANGLES[rStr] * prof;

    n.leftStick.setAttribute('transform', 'translate(438,692) rotate(' + lAngle.toFixed(2) + ')');
    n.rightStick.setAttribute('transform', 'translate(1482,692) rotate(' + rAngle.toFixed(2) + ')');

    // Continuous clockwork gears, flywheels, and wind-up keys
    const bigDeg = (t * 24) % 360;
    const smallDeg = (-t * 40) % 360;
    const flyDeg = (t * 145) % 360;
    const keyScale = Math.cos(t * 0.55);

    n.leftGearBig.setAttribute('transform', 'translate(278,698) rotate(' + bigDeg.toFixed(1) + ')');
    n.rightGearBig.setAttribute('transform', 'translate(1642,698) rotate(' + (-bigDeg).toFixed(1) + ')');
    n.leftGearSmall.setAttribute('transform', 'translate(372,648) rotate(' + smallDeg.toFixed(1) + ')');
    n.rightGearSmall.setAttribute('transform', 'translate(1548,648) rotate(' + (-smallDeg).toFixed(1) + ')');
    n.leftFlywheel.setAttribute('transform', 'translate(248,608) rotate(' + flyDeg.toFixed(1) + ')');
    n.rightFlywheel.setAttribute('transform', 'translate(1672,608) rotate(' + (-flyDeg).toFixed(1) + ')');

    const ksy = (0.35 + 0.65 * Math.abs(keyScale)).toFixed(3);
    n.leftKeyBow.setAttribute('transform', 'scale(1,' + ksy + ')');
    n.rightKeyBow.setAttribute('transform', 'scale(1,' + ksy + ')');

    // Cam shafts & pushrods coupled to stick lift
    const camDegL = ((beatFloat * 120) % 360).toFixed(1);
    const camDegR = ((-beatFloat * 120 - (rStr - 1) * 40) % 360).toFixed(1);
    n.leftCam.setAttribute('transform', 'translate(372,586) rotate(' + camDegL + ')');
    n.rightCam.setAttribute('transform', 'translate(1548,586) rotate(' + camDegR + ')');

    const lLiftY = 602 - prof * (8 + lStr * 6);
    const rLiftY = 602 - prof * (8 + rStr * 6);
    n.leftCamRoller.setAttribute('cy', lLiftY.toFixed(1));
    n.leftPushrod.setAttribute('y1', lLiftY.toFixed(1));
    n.rightCamRoller.setAttribute('cy', rLiftY.toFixed(1));
    n.rightPushrod.setAttribute('y1', rLiftY.toFixed(1));

    // Right machine variable selector slide shifts per group of 3
    const rightGroup = Math.floor(beatIdx / 3);
    const selSlot = ((rightGroup % 5) + 5) % 5;
    const selX = 1532 + selSlot * 14;
    n.rightSelector.setAttribute('x', selX.toFixed(1));
    n.rightSelector.setAttribute(
      'fill',
      this.stepNum >= 2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)'
    );

    // Height scale indicator dots
    const dotOn = phase >= 0.38 && phase <= 0.94;
    for (let s = 1; s <= 3; s++) {
      const lActive = dotOn && lStr === s;
      const rActive = dotOn && rStr === s;
      n.leftDots[s].setAttribute('fill', lActive ? 'var(--sk-accent)' : 'var(--sk-card)');
      n.leftDots[s].setAttribute('r', lActive ? '10' : '8');
      n.rightDots[s].setAttribute('fill', rActive ? 'var(--sk-accent)' : 'var(--sk-card)');
      n.rightDots[s].setAttribute('r', rActive ? '10' : '8');
    }

    // Drum impact flex & ripples right after HIT_PHASE
    const sinceHit = phase >= HIT ? (phase - HIT) : (phase + 1 - HIT);
    const lastHitIdx = phase >= HIT ? beatIdx : beatIdx - 1;
    const lastL = this.leftStrength(lastHitIdx);
    const lastR = this.rightStrength(lastHitIdx);

    const headDipL = sinceHit < 0.14 ? Math.sin((sinceHit / 0.14) * Math.PI) * (1.2 + lastL * 1.1) : 0;
    const headDipR = sinceHit < 0.14 ? Math.sin((sinceHit / 0.14) * Math.PI) * (1.2 + lastR * 1.1) : 0;
    n.leftHead.setAttribute('y', (685 + headDipL).toFixed(1));
    n.rightHead.setAttribute('y', (685 + headDipR).toFixed(1));

    const setRipples = (r1, r2, cx, str) => {
      if (sinceHit < 0.34) {
        const u = sinceHit / 0.34;
        const op1 = Math.max(0, 1 - u * 1.15);
        const op2 = Math.max(0, 1 - Math.max(0, u - 0.12) * 1.25);
        const span1 = (24 + str * 14) * (0.55 + 0.75 * u);
        const lift1 = (10 + str * 9) * (0.4 + 0.9 * u);
        const span2 = (36 + str * 18) * (0.5 + 0.85 * u);
        const lift2 = (16 + str * 13) * (0.35 + 1.0 * u);
        r1.setAttribute('d', 'M' + (cx - span1).toFixed(1) + ',682 Q' + cx + ',' + (682 - lift1).toFixed(1) + ' ' + (cx + span1).toFixed(1) + ',682');
        r1.setAttribute('opacity', op1.toFixed(2));
        r2.setAttribute('d', 'M' + (cx - span2).toFixed(1) + ',679 Q' + cx + ',' + (679 - lift2).toFixed(1) + ' ' + (cx + span2).toFixed(1) + ',679');
        r2.setAttribute('opacity', (op2 * 0.75).toFixed(2));
      } else {
        r1.setAttribute('opacity', '0');
        r2.setAttribute('opacity', '0');
      }
    };
    setRipples(n.leftRipple1, n.leftRipple2, 610, lastL);
    setRipples(n.rightRipple1, n.rightRipple2, 1310, lastR);

    // Pennant cords: advance smoothly by one slot right after each strike
    const cordFloat = (t - HIT * BEAT) / BEAT;
    const completedIdx = Math.floor(cordFloat) + OFFSET;
    const cordPhase = cordFloat - Math.floor(cordFloat);
    const shiftFrac = cordPhase < 0.36 ? 1 - Math.pow(1 - cordPhase / 0.36, 3) : 1;

    // Pulleys turn smoothly with the cord advance
    const pulleyDeg = (completedIdx + shiftFrac) * 95;
    n.leftPulleyA.setAttribute('transform', 'translate(194,444) rotate(' + (-pulleyDeg).toFixed(1) + ')');
    n.leftPulleyB.setAttribute('transform', 'translate(720,444) rotate(' + (-pulleyDeg).toFixed(1) + ')');
    n.rightPulleyA.setAttribute('transform', 'translate(1200,444) rotate(' + pulleyDeg.toFixed(1) + ')');
    n.rightPulleyB.setAttribute('transform', 'translate(1726,444) rotate(' + pulleyDeg.toFixed(1) + ')');

    const updateCord = (slots, dir, originX, strengthFn) => {
      for (let k = 0; k < slots.length; k++) {
        const strokeIdx = completedIdx - k;
        const s = strengthFn.call(this, strokeIdx);
        const h = this.PENNANT_H[s];
        const posSlots = k + shiftFrac - 1;
        const x = originX + dir * posSlots * this.SLOT_W;
        const sway =
          Math.sin(t * 2.1 + k * 0.9) * 2.2 +
          (cordPhase < 0.55 ? dir * Math.sin((cordPhase / 0.55) * Math.PI * 2) * (1 - cordPhase / 0.55) * 9 : 0);

        const slot = slots[k];
        slot.g.setAttribute('transform', 'translate(' + x.toFixed(1) + ',448) rotate(' + sway.toFixed(1) + ')');
        slot.flag.setAttribute('points', '-15,3 15,3 0,' + h);
        slot.stripe.setAttribute('y1', (h * 0.34).toFixed(1));
        slot.stripe.setAttribute('y2', (h * 0.34).toFixed(1));
        const halfW = 15 * (1 - 0.34) - 2;
        slot.stripe.setAttribute('x1', (-halfW).toFixed(1));
        slot.stripe.setAttribute('x2', halfW.toFixed(1));

        const isNewest = k === 0;
        slot.flag.setAttribute(
          'fill',
          isNewest ? 'var(--sk-accent)' : s === 3 ? 'var(--sk-blue-band)' : s === 2 ? 'var(--sk-blue-mid)' : 'var(--sk-pale-strong)'
        );
        slot.stripe.setAttribute('stroke', isNewest ? 'var(--sk-accent-soft)' : s === 1 ? 'var(--sk-blue-line)' : 'var(--sk-pale)');

        // Group-of-3 separator bead between groups
        const isGroupStart = ((strokeIdx % 3) + 3) % 3 === 0;
        slot.bead.setAttribute('cx', (dir * (this.SLOT_W * 0.5)).toFixed(1));
        slot.bead.setAttribute('opacity', isGroupStart ? '1' : '0');
      }
    };

    updateCord(this.leftPennants, -1, 666, this.leftStrength);
    updateCord(this.rightPennants, 1, 1254, this.rightStrength);

    // Step 2: reveal 3-beat group brackets beneath the pennant cords
    const step2Alpha =
      this.stepNum >= 2 ? Math.min(1, Math.max(0, (t - (api.stepStarted || 0)) / 0.55)) : 0;
    n.leftBracketsGroup.setAttribute('opacity', step2Alpha.toFixed(2));
    n.rightBracketsGroup.setAttribute('opacity', step2Alpha.toFixed(2));

    if (step2Alpha > 0) {
      const updateBrackets = (brackets, dir, originX, strokeColor) => {
        const curGroup = Math.floor(completedIdx / 3);
        for (let b = 0; b < brackets.length; b++) {
          const gIdx = curGroup - b;
          const centerIdx = gIdx * 3 + 1;
          const kCenter = completedIdx - centerIdx;
          const cx = originX + dir * (kCenter + shiftFrac - 1) * this.SLOT_W;
          const halfSpan = this.SLOT_W * 1.15;
          brackets[b].setAttribute(
            'd',
            'M' + (cx - halfSpan).toFixed(1) + ',512 L' + (cx - halfSpan).toFixed(1) + ',519 L' + (cx + halfSpan).toFixed(1) + ',519 L' + (cx + halfSpan).toFixed(1) + ',512'
          );
          brackets[b].setAttribute('stroke', b === 0 ? strokeColor : 'var(--sk-blue-line)');
        }
      };
      updateBrackets(this.leftBrackets, -1, 666, 'var(--sk-blue-mid)');
      updateBrackets(this.rightBrackets, 1, 1254, 'var(--sk-accent)');
    }

    // Quiet ambient motion: subtle stage lamp breathing & curtain sway
    const lampPulse = (0.78 + 0.22 * Math.sin(t * 1.4)).toFixed(2);
    n.leftLampLens.setAttribute('opacity', lampPulse);
    n.rightLampLens.setAttribute('opacity', lampPulse);

    const curtainSway = (Math.sin(t * 0.65) * 1.6).toFixed(2);
    n.leftCurtain.setAttribute('transform', 'translate(' + curtainSway + ',0)');
    n.rightCurtain.setAttribute('transform', 'translate(' + (-curtainSway) + ',0)');
  },

  dispose() {},
});
