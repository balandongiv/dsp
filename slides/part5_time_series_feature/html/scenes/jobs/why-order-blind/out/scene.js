Scene.register('why-order-blind', (function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Exact same multiset in both strips: 3 Short, 4 Medium, 2 Long (9 bars per cycle)
  const LENGTHS = { S: 62, M: 98, L: 136 };
  const GAP = 24;

  // Original recorded sequence: smoothly clustered (high serial correlation)
  const SEQ_ORIG = ['S', 'S', 'S', 'M', 'M', 'M', 'M', 'L', 'L'];
  // Shuffled sequence: jagged, alternating (order destroyed, counts identical)
  const SEQ_SHUF = ['L', 'S', 'M', 'L', 'S', 'M', 'M', 'S', 'M'];

  const BELT_SPEED = 58; // px per second
  const CRANE_PERIOD = 4.6; // seconds per pick-and-place shuffle cycle

  // Compute cumulative layout positions for a sequence
  function buildSequenceLayout(seq) {
    const items = [];
    let cursor = 0;
    for (let i = 0; i < seq.length; i++) {
      const type = seq[i];
      const w = LENGTHS[type];
      items.push({ type: type, w: w, offset: cursor + w * 0.5 });
      cursor += w + GAP;
    }
    return { items: items, totalLen: cursor };
  }

  const LAYOUT_ORIG = buildSequenceLayout(SEQ_ORIG);
  const LAYOUT_SHUF = buildSequenceLayout(SEQ_SHUF);

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(edge0, edge1, x) {
    const u = clamp((x - edge0) / (edge1 - edge0), 0, 1);
    return u * u * (3 - 2 * u);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function el(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
    }
    return node;
  }

  // Create a flat textbook heartbeat interval bar with hearts at both ends
  function createIntervalBar(w, isShuffled) {
    const g = el('g');
    const half = w * 0.5;
    const fill = isShuffled ? 'var(--sk-accent-soft)' : 'var(--sk-card)';
    const stroke = isShuffled ? 'var(--sk-accent)' : 'var(--sk-navy)';
    const groove = isShuffled ? 'var(--sk-accent)' : 'var(--sk-blue-line)';
    const heartHref = isShuffled ? '#why-order-blind-heart-shuf' : '#why-order-blind-heart-orig';

    g.appendChild(el('rect', {
      x: -half,
      y: -12,
      width: w,
      height: 24,
      rx: 6,
      fill: fill,
      stroke: stroke,
      'stroke-width': 3.2
    }));

    const grooveHalf = Math.max(8, half - 17);
    g.appendChild(el('line', {
      x1: -grooveHalf,
      y1: 0,
      x2: grooveHalf,
      y2: 0,
      stroke: groove,
      'stroke-width': 2.4,
      'stroke-linecap': 'round'
    }));

    const leftHeart = el('use', { href: heartHref, x: -half, y: 0 });
    const rightHeart = el('use', { href: heartHref, x: half, y: 0 });
    g.appendChild(leftHeart);
    g.appendChild(rightHeart);

    return g;
  }

  // Create a transition tick marker between consecutive bars (Step 3)
  function createTransitionMarker(isLargeJump, isShuffled) {
    const g = el('g');
    if (isShuffled) {
      const h = isLargeJump ? 18 : 10;
      g.appendChild(el('path', {
        d: 'M-6 ' + (-h) + ' L0 ' + (-h - 7) + ' L6 ' + (-h) + ' M0 ' + (-h - 7) + ' L0 0',
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 3,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round'
      }));
    } else {
      g.appendChild(el('path', {
        d: 'M-7 -8 L7 -8',
        fill: 'none',
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': 3,
        'stroke-linecap': 'round'
      }));
    }
    return g;
  }

  // Persistent scene state
  let currentStep = 1;
  let refs = null;

  function setup(api) {
    const root = api.slide;
    const q = function (id) {
      return root.querySelector('#why-order-blind-' + id);
    };

    const upperCleatsWrap = q('upper-cleats');
    const lowerCleatsWrap = q('lower-cleats');
    const upperRollersWrap = q('upper-rollers');
    const lowerRollersWrap = q('lower-rollers');
    const upperBarsWrap = q('upper-bars');
    const lowerBarsWrap = q('lower-bars');
    const orderUpperWrap = q('order-upper');
    const orderLowerWrap = q('order-lower');

    // Clear any prior dynamic content on re-setup
    [upperCleatsWrap, lowerCleatsWrap, upperRollersWrap, lowerRollersWrap,
      upperBarsWrap, lowerBarsWrap, orderUpperWrap, orderLowerWrap].forEach(function (node) {
      if (node) {
        while (node.firstChild) node.removeChild(node.firstChild);
      }
    });

    // 1. Build belt cleats groups (scrolling seamlessly by 44px pitch)
    const cleatPitch = 44;
    const upperCleatsGroup = el('g');
    for (let x = 60; x <= 1380; x += cleatPitch) {
      upperCleatsGroup.appendChild(el('rect', {
        x: x,
        y: 526,
        width: 12,
        height: 8,
        rx: 2,
        fill: 'var(--sk-blue-deep)'
      }));
    }
    upperCleatsWrap.appendChild(upperCleatsGroup);

    const lowerCleatsGroup = el('g');
    for (let x = 320; x <= 1380; x += cleatPitch) {
      lowerCleatsGroup.appendChild(el('rect', {
        x: x,
        y: 676,
        width: 12,
        height: 8,
        rx: 2,
        fill: 'var(--sk-blue-deep)'
      }));
    }
    lowerCleatsWrap.appendChild(lowerCleatsGroup);

    // 2. Build rotating conveyor rollers
    const upperRollers = [];
    for (let rx = 128; rx <= 1308; rx += 118) {
      const wrap = el('g', { transform: 'translate(' + rx + ' 546)' });
      const spin = el('g');
      spin.appendChild(el('use', { href: '#why-order-blind-roller' }));
      wrap.appendChild(spin);
      upperRollersWrap.appendChild(wrap);
      upperRollers.push(spin);
    }

    const lowerRollers = [];
    for (let rx = 374; rx <= 1310; rx += 117) {
      const wrap = el('g', { transform: 'translate(' + rx + ' 696)' });
      const spin = el('g');
      spin.appendChild(el('use', { href: '#why-order-blind-roller' }));
      wrap.appendChild(spin);
      lowerRollersWrap.appendChild(wrap);
      lowerRollers.push(spin);
    }

    // 3. Build pooled interval bars (2 full cycles = 18 bars on each belt so wraparound is seamless)
    const upperBars = [];
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < LAYOUT_ORIG.items.length; i++) {
        const item = LAYOUT_ORIG.items[i];
        const bar = createIntervalBar(item.w, false);
        upperBarsWrap.appendChild(bar);
        upperBars.push({
          node: bar,
          baseOffset: c * LAYOUT_ORIG.totalLen + item.offset,
          type: item.type,
          w: item.w
        });
      }
    }

    const lowerBars = [];
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < LAYOUT_SHUF.items.length; i++) {
        const item = LAYOUT_SHUF.items[i];
        const bar = createIntervalBar(item.w, true);
        lowerBarsWrap.appendChild(bar);
        lowerBars.push({
          node: bar,
          baseOffset: c * LAYOUT_SHUF.totalLen + item.offset,
          type: item.type,
          w: item.w
        });
      }
    }

    // 4. Build Step 3 sequence transition markers (between adjacent bars)
    const upperMarkers = [];
    for (let i = 0; i < LAYOUT_ORIG.items.length; i++) {
      const cur = LAYOUT_ORIG.items[i];
      const next = LAYOUT_ORIG.items[(i + 1) % LAYOUT_ORIG.items.length];
      const isJump = cur.type !== next.type;
      const m = createTransitionMarker(isJump, false);
      orderUpperWrap.appendChild(m);
      upperMarkers.push({
        node: m,
        baseOffset: cur.offset + cur.w * 0.5 + GAP * 0.5
      });
    }

    const lowerMarkers = [];
    for (let i = 0; i < LAYOUT_SHUF.items.length; i++) {
      const cur = LAYOUT_SHUF.items[i];
      const next = LAYOUT_SHUF.items[(i + 1) % LAYOUT_SHUF.items.length];
      const isJump = (cur.type === 'L' && next.type === 'S') || (cur.type === 'S' && next.type === 'L') || cur.type !== next.type;
      const m = createTransitionMarker(isJump, true);
      orderLowerWrap.appendChild(m);
      lowerMarkers.push({
        node: m,
        baseOffset: cur.offset + cur.w * 0.5 + GAP * 0.5
      });
    }

    refs = {
      cleatPitch: cleatPitch,
      upperCleatsGroup: upperCleatsGroup,
      lowerCleatsGroup: lowerCleatsGroup,
      upperRollers: upperRollers,
      lowerRollers: lowerRollers,
      upperBars: upperBars,
      lowerBars: lowerBars,
      upperBarsWrap: upperBarsWrap,
      lowerBarsWrap: lowerBarsWrap,
      upperMarkers: upperMarkers,
      lowerMarkers: lowerMarkers,
      orderMarkersWrap: q('order-markers'),
      motorPulley1: q('motor-pulley-1'),
      motorPulley2: q('motor-pulley-2'),
      feedLamp: q('feed-lamp'),
      festoonCable: q('festoon-cable'),
      craneTrolley: q('crane-trolley'),
      craneRod: q('crane-rod'),
      craneHead: q('crane-head'),
      jawLeft: q('jaw-left'),
      jawRight: q('jaw-right'),
      cranePayload: q('crane-payload'),
      payloadBody: q('payload-body'),
      payloadGroove: q('payload-groove'),
      payloadHeartL: q('payload-heart-l'),
      payloadHeartR: q('payload-heart-r'),
      vaneUpper: q('vane-upper'),
      vaneLower: q('vane-lower'),
      bin1OrigTop: q('bin1-orig-top'),
      bin2OrigTop: q('bin2-orig-top'),
      bin3OrigTop: q('bin3-orig-top'),
      bin1ShufTop: q('bin1-shuf-top'),
      bin2ShufTop: q('bin2-shuf-top'),
      bin3ShufTop: q('bin3-shuf-top'),
      binsShufWrap: q('bins-shuf'),
      bin1ShufStack: q('bin1-shuf-stack'),
      bin2ShufStack: q('bin2-shuf-stack'),
      bin3ShufStack: q('bin3-shuf-stack'),
      levelBars: q('level-bars'),
      labelSame: q('label-same'),
      labelDiff: q('label-diff'),
      lastPayloadType: ''
    };
  }

  function step(n) {
    currentStep = clamp(n | 0, 1, 3);
  }

  function updatePayloadWidth(type) {
    if (!refs || refs.lastPayloadType === type) return;
    refs.lastPayloadType = type;
    const w = LENGTHS[type];
    const half = w * 0.5;
    const grooveHalf = Math.max(8, half - 17);
    refs.payloadBody.setAttribute('x', (-half).toFixed(1));
    refs.payloadBody.setAttribute('width', w.toFixed(1));
    refs.payloadGroove.setAttribute('x1', (-grooveHalf).toFixed(1));
    refs.payloadGroove.setAttribute('x2', grooveHalf.toFixed(1));
    refs.payloadHeartL.setAttribute('x', (-half).toFixed(1));
    refs.payloadHeartR.setAttribute('x', half.toFixed(1));
  }

  function draw(api, t) {
    if (!refs) return;

    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    // Step reveal blends (strictly 0 before their step, smooth ease-in on entry, instant 1 if jumped past)
    const s2 = currentStep > 2 ? 1 : currentStep === 2 ? smoothstep(0, 0.85, stepElapsed) : 0;
    const s2Bins = currentStep > 2 ? 1 : currentStep === 2 ? smoothstep(0.25, 1.35, stepElapsed) : 0;
    const s3 = currentStep >= 3 ? smoothstep(0, 0.85, stepElapsed) : 0;

    // 1. CONTINUOUS UPPER CONVEYOR MOTION (Original recorded intervals)
    const scrollUpper = t * BELT_SPEED;
    const cleatShiftU = scrollUpper % refs.cleatPitch;
    refs.upperCleatsGroup.setAttribute('transform', 'translate(' + cleatShiftU.toFixed(1) + ' 0)');

    const rollerDegU = (scrollUpper * 4.8) % 360;
    for (let i = 0; i < refs.upperRollers.length; i++) {
      refs.upperRollers[i].setAttribute('transform', 'rotate(' + rollerDegU.toFixed(1) + ')');
    }
    refs.motorPulley1.setAttribute('transform', 'translate(234 596) rotate(' + (rollerDegU * 1.4).toFixed(1) + ')');

    // Feed portal indicator lamp subtle breathing
    const lampOpacity = 0.65 + 0.35 * Math.sin(t * 2.6);
    refs.feedLamp.setAttribute('opacity', lampOpacity.toFixed(2));

    // Position upper interval bars seamlessly along x [20 .. 1380]
    const spanU = LAYOUT_ORIG.totalLen * 2;
    for (let i = 0; i < refs.upperBars.length; i++) {
      const b = refs.upperBars[i];
      let x = ((b.baseOffset + scrollUpper) % spanU) - 180;
      if (x < -180) x += spanU;
      b.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 510)');
    }

    // 2. LOWER CONVEYOR MOTION (Active from Step 2 onward)
    refs.lowerBarsWrap.setAttribute('opacity', s2.toFixed(3));
    const scrollLower = currentStep >= 2 ? t * BELT_SPEED : 0;
    const cleatShiftL = scrollLower % refs.cleatPitch;
    refs.lowerCleatsGroup.setAttribute('transform', 'translate(' + cleatShiftL.toFixed(1) + ' 0)');

    const rollerDegL = (scrollLower * 4.8) % 360;
    for (let i = 0; i < refs.lowerRollers.length; i++) {
      refs.lowerRollers[i].setAttribute('transform', 'rotate(' + rollerDegL.toFixed(1) + ')');
    }
    refs.motorPulley2.setAttribute('transform', 'translate(474 742) rotate(' + (rollerDegL * 1.4).toFixed(1) + ')');

    const spanL = LAYOUT_SHUF.totalLen * 2;
    for (let i = 0; i < refs.lowerBars.length; i++) {
      const b = refs.lowerBars[i];
      let x = ((b.baseOffset + scrollLower) % spanL) + 180;
      if (x > spanL + 180) x -= spanL;
      b.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 660)');
    }

    // 3. OVERHEAD CRANE GRIPPER SHUFFLE CYCLE (Continuous, smooth across all steps)
    const cycleIdx = Math.floor(t / CRANE_PERIOD);
    const phase = (t % CRANE_PERIOD) / CRANE_PERIOD; // [0 .. 1)

    // Pick position and drop position alternate across the sorting bay so copies genuinely exchange order
    const barType = SEQ_SHUF[cycleIdx % SEQ_SHUF.length];
    updatePayloadWidth(barType);

    const pickX = 595 + ((cycleIdx * 73) % 140);
    const dropX = 875 - ((cycleIdx * 97) % 175);

    // Target drop depth: Step 1 holds & exchanges in mid-transfer zone (y=588); Step 2+ lowers onto lower belt (y=660)
    const upperBarY = 510;
    const midHoverY = 588;
    const lowerBarY = lerp(midHoverY, 660, s2);
    const carryArcY = 556;

    let craneX = pickX;
    let gripY = upperBarY; // center of gripped bar
    let jawAngle = 22;     // degrees open
    let carrying = false;

    if (phase < 0.14) {
      // Lower onto upper belt and clamp copy
      const u = smoothstep(0, 0.14, phase);
      craneX = pickX;
      gripY = lerp(carryArcY, upperBarY, u);
      jawAngle = lerp(24, 4, u);
      carrying = u > 0.72;
    } else if (phase < 0.50) {
      // Arc smoothly across to swapped position
      const u = smoothstep(0.14, 0.50, phase);
      craneX = lerp(pickX, dropX, u);
      const arcLift = Math.sin(u * Math.PI) * 24;
      gripY = lerp(upperBarY, carryArcY, u) - arcLift * 0.5;
      jawAngle = 4;
      carrying = true;
    } else if (phase < 0.68) {
      // Lower down to transfer zone (Step 1) or onto lower belt (Step 2+)
      const u = smoothstep(0.50, 0.68, phase);
      craneX = dropX;
      gripY = lerp(carryArcY, lowerBarY, u);
      jawAngle = lerp(4, 24, smoothstep(0.62, 0.68, phase));
      carrying = phase < 0.64;
    } else if (phase < 0.80) {
      // Retract upward cleanly
      const u = smoothstep(0.68, 0.80, phase);
      craneX = dropX;
      gripY = lerp(lowerBarY, carryArcY, u);
      jawAngle = 24;
      carrying = false;
    } else {
      // Return trolley smoothly toward next pick position
      const nextPickX = 595 + (((cycleIdx + 1) * 73) % 140);
      const u = smoothstep(0.80, 1.0, phase);
      craneX = lerp(dropX, nextPickX, u);
      gripY = carryArcY;
      jawAngle = 24;
      carrying = false;
    }

    // Apply crane trolley & telescopic piston transforms
    const headRelY = clamp(gripY - 477 - 26, 20, 175);
    const rodLen = Math.max(8, headRelY - 38);

    refs.craneTrolley.setAttribute('transform', 'translate(' + craneX.toFixed(1) + ' 477)');
    refs.craneRod.setAttribute('height', rodLen.toFixed(1));
    refs.craneHead.setAttribute('transform', 'translate(0 ' + headRelY.toFixed(1) + ')');
    refs.jawLeft.setAttribute('transform', 'translate(-14 8) rotate(' + jawAngle.toFixed(1) + ')');
    refs.jawRight.setAttribute('transform', 'translate(14 8) rotate(' + (-jawAngle).toFixed(1) + ')');

    // Update sagging flexible power cable festoon from left gantry column (x=500) to trolley
    const cableMidX = (500 + craneX) * 0.5;
    const cableSlack = 14 + Math.max(0, (960 - craneX) * 0.065);
    const cableSagY = 488 + cableSlack;
    refs.festoonCable.setAttribute(
      'd',
      'M500 488 Q' + cableMidX.toFixed(1) + ' ' + cableSagY.toFixed(1) + ' ' + (craneX - 24).toFixed(1) + ' 482'
    );

    // Copied bar held in crane jaws
    if (carrying) {
      refs.cranePayload.setAttribute('opacity', '1');
      refs.cranePayload.setAttribute('transform', 'translate(' + craneX.toFixed(1) + ' ' + gripY.toFixed(1) + ')');
    } else {
      refs.cranePayload.setAttribute('opacity', '0');
    }

    // 4. DIVERTER VANES & HISTOGRAM BIN STACKS
    const vaneAngleU = Math.sin(t * 2.9) * 14;
    refs.vaneUpper.setAttribute('transform', 'translate(1374 532) rotate(' + vaneAngleU.toFixed(1) + ')');

    const vaneAngleL = currentStep >= 2 ? Math.sin(t * 3.3 + 1.1) * 14 : 0;
    refs.vaneLower.setAttribute('transform', 'translate(1374 680) rotate(' + vaneAngleL.toFixed(1) + ')');

    // Gentle mechanical settle bounce on top blocks as bars feed into bins
    const settle1U = Math.max(0, Math.sin(t * 2.4)) * -2.5;
    const settle2U = Math.max(0, Math.sin(t * 2.4 + 2.1)) * -2.5;
    const settle3U = Math.max(0, Math.sin(t * 2.4 + 4.2)) * -2.5;
    refs.bin1OrigTop.setAttribute('transform', 'translate(0 ' + settle1U.toFixed(2) + ')');
    refs.bin2OrigTop.setAttribute('transform', 'translate(0 ' + settle2U.toFixed(2) + ')');
    refs.bin3OrigTop.setAttribute('transform', 'translate(0 ' + settle3U.toFixed(2) + ')');

    // Shuffled bin stacks rise smoothly in Step 2 to the exact same heights as original stacks
    refs.binsShufWrap.setAttribute('opacity', s2Bins.toFixed(3));
    const rise1 = (1 - s2Bins) * 120;
    const rise2 = (1 - s2Bins) * 155;
    const rise3 = (1 - s2Bins) * 85;
    refs.bin1ShufStack.setAttribute('transform', 'translate(0 ' + rise1.toFixed(1) + ')');
    refs.bin2ShufStack.setAttribute('transform', 'translate(0 ' + rise2.toFixed(1) + ')');
    refs.bin3ShufStack.setAttribute('transform', 'translate(0 ' + rise3.toFixed(1) + ')');

    if (currentStep >= 2) {
      const settle1S = Math.max(0, Math.sin(t * 2.4 + 0.9)) * -2.5;
      const settle2S = Math.max(0, Math.sin(t * 2.4 + 3.0)) * -2.5;
      const settle3S = Math.max(0, Math.sin(t * 2.4 + 5.1)) * -2.5;
      refs.bin1ShufTop.setAttribute('transform', 'translate(0 ' + settle1S.toFixed(2) + ')');
      refs.bin2ShufTop.setAttribute('transform', 'translate(0 ' + settle2S.toFixed(2) + ')');
      refs.bin3ShufTop.setAttribute('transform', 'translate(0 ' + settle3S.toFixed(2) + ')');
    }

    // Equal-height level bars appear once stacks meet
    const levelOpacity = currentStep > 2 ? 1 : currentStep === 2 ? smoothstep(0.95, 1.45, stepElapsed) : 0;
    refs.levelBars.setAttribute('opacity', levelOpacity.toFixed(3));

    // 5. STEP 2 & STEP 3 LABELS AND ORDER-DIFFERENCE MARKERS
    refs.labelSame.setAttribute('opacity', levelOpacity.toFixed(3));
    refs.labelDiff.setAttribute('opacity', s3.toFixed(3));
    refs.orderMarkersWrap.setAttribute('opacity', s3.toFixed(3));

    if (s3 > 0.01) {
      for (let i = 0; i < refs.upperMarkers.length; i++) {
        const m = refs.upperMarkers[i];
        let x = ((m.baseOffset + scrollUpper) % LAYOUT_ORIG.totalLen) + 120;
        if (x > 1340) x -= LAYOUT_ORIG.totalLen;
        m.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 496)');
      }
      for (let i = 0; i < refs.lowerMarkers.length; i++) {
        const m = refs.lowerMarkers[i];
        let x = ((m.baseOffset + scrollLower) % LAYOUT_SHUF.totalLen) + 340;
        if (x > 1340) x -= LAYOUT_SHUF.totalLen;
        m.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 646)');
      }
    }
  }

  function dispose() {
    refs = null;
  }

  return {
    setup: setup,
    step: step,
    draw: draw,
    dispose: dispose
  };
})());
