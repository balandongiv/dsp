Scene.register('why-late-damage', (function () {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const ID_PREFIX = 'why-late-damage-';

  // Constant illustrative angular velocities (clockwise = positive in SVG)
  const SHAFT_DEG_PER_SEC = 108;             // 0.30 rev/s steady clockwise
  const CAGE_RATIO = 0.41;                   // cage revolves slower than shaft
  const CAGE_DEG_PER_SEC = SHAFT_DEG_PER_SEC * CAGE_RATIO;
  const BALL_SPIN_DEG_PER_SEC = -SHAFT_DEG_PER_SEC * 1.85; // counter-clockwise roll on outer race

  // Fixed initial phase offsets so the three identical rigs do not look artificially cloned
  const RIG_PHASES = [0, 118, 236];

  // Fallback cable geometry matching #why-late-damage-accel-cable
  const CABLE_SEG1 = [
    { x: 1182, y: 744 },
    { x: 1222, y: 744 },
    { x: 1206, y: 838 },
    { x: 1238, y: 838 }
  ];
  const CABLE_SEG2 = [
    { x: 1238, y: 838 },
    { x: 1266, y: 838 },
    { x: 1268, y: 814 },
    { x: 1268, y: 790 }
  ];

  let state = null;

  function el(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return node;
  }

  function clearNode(node) {
    if (!node) return;
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function smoothstep(edge0, edge1, x) {
    const t = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3 - 2 * t);
  }

  function posMod(v, m) {
    return ((v % m) + m) % m;
  }

  function stripIds(node) {
    if (node.nodeType !== 1) return;
    if (node.hasAttribute('id')) node.removeAttribute('id');
    const children = node.children;
    for (let i = 0; i < children.length; i++) {
      stripIds(children[i]);
    }
  }

  function safeBBox(node) {
    if (!node || typeof node.getBBox !== 'function') return null;
    try {
      const b = node.getBBox();
      if (b && isFinite(b.x) && isFinite(b.y) && isFinite(b.width) && isFinite(b.height)) {
        return b;
      }
    } catch (e) {
      // Ignore if SVG is not laid out
    }
    return null;
  }

  function evalCubic(seg, u) {
    const inv = 1 - u;
    const inv2 = inv * inv;
    const u2 = u * u;
    const b0 = inv2 * inv;
    const b1 = 3 * inv2 * u;
    const b2 = 3 * inv * u2;
    const b3 = u2 * u;
    return {
      x: b0 * seg[0].x + b1 * seg[1].x + b2 * seg[2].x + b3 * seg[3].x,
      y: b0 * seg[0].y + b1 * seg[1].y + b2 * seg[2].y + b3 * seg[3].y
    };
  }

  function buildCableLookup(cableEl, samples) {
    const pts = [];
    let usedDom = false;
    if (cableEl && typeof cableEl.getTotalLength === 'function' && typeof cableEl.getPointAtLength === 'function') {
      try {
        const len = cableEl.getTotalLength();
        if (len > 1) {
          for (let i = 0; i <= samples; i++) {
            const p = cableEl.getPointAtLength((i / samples) * len);
            pts.push({ x: p.x, y: p.y });
          }
          usedDom = true;
        }
      } catch (e) {
        usedDom = false;
      }
    }
    if (!usedDom) {
      // Fallback: two cubic segments weighted roughly by arc length (68% seg1, 32% seg2)
      const split = 0.68;
      for (let i = 0; i <= samples; i++) {
        const u = i / samples;
        if (u <= split) {
          pts.push(evalCubic(CABLE_SEG1, u / split));
        } else {
          pts.push(evalCubic(CABLE_SEG2, (u - split) / (1 - split)));
        }
      }
    }
    return pts;
  }

  function sampleCable(pts, u) {
    const clamped = clamp01(u);
    const maxIdx = pts.length - 1;
    const f = clamped * maxIdx;
    const i0 = Math.floor(f);
    const i1 = i0 < maxIdx ? i0 + 1 : maxIdx;
    const frac = f - i0;
    const p0 = pts[i0];
    const p1 = pts[i1];
    return {
      x: p0.x + (p1.x - p0.x) * frac,
      y: p0.y + (p1.y - p0.y) * frac
    };
  }

  // Wraps children inside a clipped <g> so the clip-path stays fixed while contents scroll seamlessly
  function prepareScrollGroup(container, fallbackPeriod) {
    if (!container) return null;

    const existing = container.querySelector('[data-scroll-wrap="1"]');
    if (existing) {
      const savedPeriod = parseFloat(existing.getAttribute('data-scroll-period')) || fallbackPeriod;
      return { wrap: existing, period: savedPeriod };
    }

    const elemChildren = [];
    for (let i = 0; i < container.childNodes.length; i++) {
      if (container.childNodes[i].nodeType === 1) {
        elemChildren.push(container.childNodes[i]);
      }
    }
    if (elemChildren.length === 0) return null;

    const wrap = el('g', { 'data-scroll-wrap': '1' });
    const tileA = el('g');
    for (let i = 0; i < elemChildren.length; i++) {
      tileA.appendChild(elemChildren[i]);
    }
    wrap.appendChild(tileA);
    container.appendChild(wrap);

    // Inspect vertical centers to determine uniform spacing and seamless tile span
    const yCenters = [];
    for (let i = 0; i < elemChildren.length; i++) {
      const b = safeBBox(elemChildren[i]);
      if (b) {
        const cy = b.y + b.height * 0.5;
        let duplicate = false;
        for (let j = 0; j < yCenters.length; j++) {
          if (Math.abs(yCenters[j] - cy) < 1.5) {
            duplicate = true;
            break;
          }
        }
        if (!duplicate) yCenters.push(cy);
      }
    }
    yCenters.sort(function (a, b) { return a - b; });

    let period = fallbackPeriod;
    let span = fallbackPeriod;

    if (yCenters.length >= 2) {
      const diffs = [];
      for (let i = 0; i < yCenters.length - 1; i++) {
        diffs.push(yCenters[i + 1] - yCenters[i]);
      }
      diffs.sort(function (a, b) { return a - b; });
      const medianDiff = diffs[Math.floor(diffs.length / 2)];
      let uniform = medianDiff > 2;
      for (let i = 0; i < diffs.length; i++) {
        if (Math.abs(diffs[i] - medianDiff) > 2.5) {
          uniform = false;
          break;
        }
      }
      if (uniform) {
        period = medianDiff;
        span = yCenters.length * medianDiff;
      } else {
        const fullBox = safeBBox(tileA);
        span = Math.max(fallbackPeriod, fullBox ? Math.ceil(fullBox.height) : fallbackPeriod);
        period = span;
      }
    } else {
      const fullBox = safeBBox(tileA);
      span = Math.max(fallbackPeriod, fullBox ? Math.ceil(fullBox.height) : fallbackPeriod);
      period = span;
    }

    const tileB = tileA.cloneNode(true);
    stripIds(tileB);
    tileB.setAttribute('transform', 'translate(0, ' + (-span).toFixed(2) + ')');
    wrap.appendChild(tileB);
    wrap.setAttribute('data-scroll-period', period.toFixed(2));

    return { wrap: wrap, period: period };
  }

  function arcPath(radius, startDeg, endDeg) {
    const rad = Math.PI / 180;
    const x1 = radius * Math.cos(startDeg * rad);
    const y1 = radius * Math.sin(startDeg * rad);
    const x2 = radius * Math.cos(endDeg * rad);
    const y2 = radius * Math.sin(endDeg * rad);
    const largeArc = Math.abs(endDeg - startDeg) > 180 ? 1 : 0;
    return 'M ' + x1.toFixed(2) + ' ' + y1.toFixed(2) +
      ' A ' + radius + ' ' + radius + ' 0 ' + largeArc + ' 1 ' +
      x2.toFixed(2) + ' ' + y2.toFixed(2);
  }

  function buildMotionArcs(container) {
    if (!container) return null;
    clearNode(container);

    // Inner shaft-speed arcs between shaft-end and balls (r = 31)
    const shaftGroup = el('g', { opacity: '0.52' });
    shaftGroup.appendChild(el('path', {
      d: arcPath(31, -35, 20),
      fill: 'none',
      stroke: 'var(--sk-blue-line)',
      'stroke-width': '2.4',
      'stroke-linecap': 'round'
    }));
    shaftGroup.appendChild(el('path', {
      d: arcPath(31, 145, 200),
      fill: 'none',
      stroke: 'var(--sk-blue-line)',
      'stroke-width': '2.4',
      'stroke-linecap': 'round'
    }));

    // Outer cage-speed arcs outside the nine balls (r = 60)
    const cageGroup = el('g', { opacity: '0.42' });
    cageGroup.appendChild(el('path', {
      d: arcPath(60, -70, -34),
      fill: 'none',
      stroke: 'var(--sk-pale-border)',
      'stroke-width': '2.2',
      'stroke-linecap': 'round'
    }));
    cageGroup.appendChild(el('path', {
      d: arcPath(60, 50, 86),
      fill: 'none',
      stroke: 'var(--sk-pale-border)',
      'stroke-width': '2.2',
      'stroke-linecap': 'round'
    }));
    cageGroup.appendChild(el('path', {
      d: arcPath(60, 170, 206),
      fill: 'none',
      stroke: 'var(--sk-pale-border)',
      'stroke-width': '2.2',
      'stroke-linecap': 'round'
    }));

    container.appendChild(shaftGroup);
    container.appendChild(cageGroup);
    return { shaftGroup: shaftGroup, cageGroup: cageGroup };
  }

  function buildFanAir(container) {
    if (!container) return [];
    clearNode(container);

    const ySlots = [-20, 0, 20];
    const wisps = [];
    for (let i = 0; i < ySlots.length; i++) {
      const y = ySlots[i];
      const wisp = el('path', {
        d: 'M -10 ' + y + ' Q -2 ' + (y - 2.5) + ' 6 ' + y,
        fill: 'none',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2.4',
        'stroke-linecap': 'round',
        opacity: '0'
      });
      container.appendChild(wisp);
      wisps.push({ el: wisp, y: y, offset: i / ySlots.length });
    }
    return wisps;
  }

  function buildAccelPulses(container, count) {
    if (!container) return [];
    clearNode(container);
    const pulses = [];
    for (let i = 0; i < count; i++) {
      const dot = el('circle', {
        cx: '1182',
        cy: '744',
        r: '4.2',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-accent)',
        'stroke-width': '2.4',
        opacity: '0'
      });
      container.appendChild(dot);
      pulses.push({ el: dot, offset: i / count });
    }
    return pulses;
  }

  function buildStepFocus(container, firstCardEl, damageCardEl, arrowEl) {
    if (!container) return null;
    clearNode(container);

    const b1 = safeBBox(firstCardEl) || { x: 134, y: 620, width: 320, height: 64 };
    const b2 = safeBBox(damageCardEl) || { x: 134, y: 722, width: 320, height: 102 };
    const ba = safeBBox(arrowEl);

    const pad = 3;
    const firstRing = el('rect', {
      x: (b1.x - pad).toFixed(1),
      y: (b1.y - pad).toFixed(1),
      width: (b1.width + pad * 2).toFixed(1),
      height: (b1.height + pad * 2).toFixed(1),
      rx: '12',
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '4',
      opacity: '0'
    });

    const damageRing = el('rect', {
      x: (b2.x - pad).toFixed(1),
      y: (b2.y - pad).toFixed(1),
      width: (b2.width + pad * 2).toFixed(1),
      height: (b2.height + pad * 2).toFixed(1),
      rx: '12',
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '4',
      opacity: '0'
    });

    const arrowX = ba ? (ba.x + ba.width * 0.5) : (b1.x + b1.width * 0.5);
    const arrowY0 = ba ? (ba.y + 4) : (b1.y + b1.height + 6);
    const arrowY1 = ba ? (ba.y + ba.height - 6) : (b2.y - 6);

    const arrowDot = el('circle', {
      cx: arrowX.toFixed(1),
      cy: arrowY0.toFixed(1),
      r: '5',
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-card)',
      'stroke-width': '2',
      opacity: '0'
    });

    const minX = Math.min(b1.x, b2.x) - 10;
    const minY = b1.y - 10;
    const maxX = Math.max(b1.x + b1.width, b2.x + b2.width) + 10;
    const maxY = b2.y + b2.height + 10;

    const contextFrame = el('rect', {
      x: minX.toFixed(1),
      y: minY.toFixed(1),
      width: (maxX - minX).toFixed(1),
      height: (maxY - minY).toFixed(1),
      rx: '16',
      fill: 'none',
      stroke: 'var(--sk-blue-line)',
      'stroke-width': '2.8',
      'stroke-dasharray': '10 7',
      opacity: '0'
    });

    container.appendChild(contextFrame);
    container.appendChild(firstRing);
    container.appendChild(damageRing);
    container.appendChild(arrowDot);

    return {
      firstRing: firstRing,
      damageRing: damageRing,
      arrowDot: arrowDot,
      contextFrame: contextFrame,
      arrowX: arrowX,
      arrowY0: arrowY0,
      arrowY1: arrowY1
    };
  }

  function setup(api) {
    const slide = api && api.slide;
    if (!slide) return;

    function q(suffix) {
      return slide.querySelector('#' + ID_PREFIX + suffix);
    }

    const rigs = [];
    for (let i = 1; i <= 3; i++) {
      const prefix = 'rig' + i + '-';
      const cage = q(prefix + 'cage');
      const shaftEnd = q(prefix + 'shaft-end');
      const rotArrow = q(prefix + 'rot-arrow');
      const shaftStripe = prepareScrollGroup(q(prefix + 'shaft-stripe'), 22);
      const coupBolts = prepareScrollGroup(q(prefix + 'coup-bolts'), 64);
      const motionArcs = buildMotionArcs(q(prefix + 'motion-arcs'));
      const fanAir = buildFanAir(q(prefix + 'fan-air'));

      const balls = [];
      for (let b = 0; b < 9; b++) {
        const ballEl = q(prefix + 'ball-' + b);
        if (ballEl) {
          const baseTransform = (ballEl.getAttribute('transform') || '').replace(/\s*rotate\([^)]*\)/g, '').trim();
          balls.push({ el: ballEl, baseTransform: baseTransform });
        }
      }

      rigs.push({
        index: i,
        phase: RIG_PHASES[i - 1],
        cage: cage,
        shaftEnd: shaftEnd,
        rotArrow: rotArrow,
        shaftStripe: shaftStripe,
        coupBolts: coupBolts,
        motionArcs: motionArcs,
        fanAir: fanAir,
        balls: balls
      });
    }

    const cableEl = q('accel-cable');
    const cablePts = buildCableLookup(cableEl, 100);
    const accelPulses = buildAccelPulses(q('accel-pulses'), 3);
    const accel = q('accel');
    const accelLed = q('accel-led');
    const junctionLed = q('junction-led');

    const stepFocus = buildStepFocus(
      q('step-focus'),
      q('card-first-fault'),
      q('card-damage'),
      q('notice-arrow')
    );

    state = {
      rigs: rigs,
      cablePts: cablePts,
      accelPulses: accelPulses,
      accel: accel,
      accelLed: accelLed,
      junctionLed: junctionLed,
      stepFocus: stepFocus,
      currentStep: 1,
      stepStarted: (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0,
      lastT: 0
    };
  }

  function step(n, api) {
    if (!state) return;
    const clamped = Math.max(1, Math.min(3, Math.floor(Number(n) || 1)));
    state.currentStep = clamped;
    if (api && typeof api.stepStarted === 'number' && isFinite(api.stepStarted)) {
      state.stepStarted = api.stepStarted;
    } else {
      state.stepStarted = state.lastT;
    }
  }

  function draw(api, t, dt) {
    if (!state) return;
    const time = (typeof t === 'number' && isFinite(t)) ? t : 0;
    state.lastT = time;

    const stepStart = (api && typeof api.stepStarted === 'number' && isFinite(api.stepStarted))
      ? api.stepStarted
      : state.stepStarted;
    const elapsed = Math.max(0, time - stepStart);
    const curStep = state.currentStep;

    // 1. Three test rigs: identical constant clockwise shaft speed, slower cage, counter-rotating balls
    const rigs = state.rigs;
    for (let i = 0; i < rigs.length; i++) {
      const rig = rigs[i];
      const phase = rig.phase;

      const shaftDeg = (time * SHAFT_DEG_PER_SEC + phase) % 360;
      const cageDeg = (time * CAGE_DEG_PER_SEC + phase * CAGE_RATIO) % 360;
      const ballDeg = (time * BALL_SPIN_DEG_PER_SEC - phase * 1.85) % 360;

      if (rig.shaftEnd) {
        rig.shaftEnd.setAttribute('transform', 'translate(510, 0) rotate(' + shaftDeg.toFixed(2) + ')');
      }
      if (rig.cage) {
        rig.cage.setAttribute('transform', 'translate(510, 0) rotate(' + cageDeg.toFixed(2) + ')');
      }

      const balls = rig.balls;
      const ballRotStr = ' rotate(' + ballDeg.toFixed(2) + ')';
      for (let b = 0; b < balls.length; b++) {
        balls[b].el.setAttribute('transform', balls[b].baseTransform + ballRotStr);
      }

      // Clipped linear scroll synced to shaft revolution
      const shaftRevs = (time * SHAFT_DEG_PER_SEC + phase) / 360;
      if (rig.shaftStripe) {
        const dy = posMod(shaftRevs * 2.0, 1) * rig.shaftStripe.period;
        rig.shaftStripe.wrap.setAttribute('transform', 'translate(0, ' + dy.toFixed(2) + ')');
      }
      if (rig.coupBolts) {
        const dy = posMod(shaftRevs * 2.0, 1) * rig.coupBolts.period;
        rig.coupBolts.wrap.setAttribute('transform', 'translate(0, ' + dy.toFixed(2) + ')');
      }

      // Subtle clockwise motion arcs around bearing
      if (rig.motionArcs) {
        rig.motionArcs.shaftGroup.setAttribute('transform', 'rotate(' + shaftDeg.toFixed(2) + ')');
        rig.motionArcs.cageGroup.setAttribute('transform', 'rotate(' + cageDeg.toFixed(2) + ')');
      }

      // Calm breathing on the rotation direction arrow
      if (rig.rotArrow) {
        const arrowOp = 0.80 + 0.16 * Math.sin(time * 2.2 + i * 1.4);
        rig.rotArrow.setAttribute('opacity', arrowOp.toFixed(3));
      }

      // Quiet motor cooling-fan airflow wisps (independent rhythm)
      const wisps = rig.fanAir;
      for (let w = 0; w < wisps.length; w++) {
        const wisp = wisps[w];
        const u = posMod(time * 0.55 + wisp.offset + i * 0.27, 1);
        const dx = -u * 22;
        const op = Math.sin(u * Math.PI) * 0.65;
        wisp.el.setAttribute('transform', 'translate(' + dx.toFixed(2) + ', 0)');
        wisp.el.setAttribute('opacity', op.toFixed(3));
      }
    }

    // 2. Front-rig accelerometer: steady signal acquisition pulses + quiet mechanical hum + live LEDs
    const pulses = state.accelPulses;
    const pts = state.cablePts;
    for (let p = 0; p < pulses.length; p++) {
      const pulse = pulses[p];
      const u = posMod(time * 0.44 + pulse.offset, 1);
      const pos = sampleCable(pts, u);
      const fade = smoothstep(0, 0.12, u) * (1 - smoothstep(0.86, 1, u));
      pulse.el.setAttribute('cx', pos.x.toFixed(1));
      pulse.el.setAttribute('cy', pos.y.toFixed(1));
      pulse.el.setAttribute('opacity', (fade * 0.95).toFixed(3));
    }

    if (state.accel) {
      const humY = 0.55 * Math.sin(time * 28.0);
      state.accel.setAttribute('transform', 'translate(0, ' + humY.toFixed(2) + ')');
    }

    if (state.accelLed) {
      const ledBeat = 0.5 + 0.5 * Math.sin(time * 3.8);
      state.accelLed.setAttribute('opacity', (0.62 + 0.38 * ledBeat).toFixed(3));
      state.accelLed.setAttribute('r', (3.3 + 0.45 * ledBeat).toFixed(2));
    }

    if (state.junctionLed) {
      const jBeat = 0.5 + 0.5 * Math.sin(time * 3.8 - 1.1);
      state.junctionLed.setAttribute('opacity', (0.62 + 0.38 * jBeat).toFixed(3));
      state.junctionLed.setAttribute('r', (4.3 + 0.45 * jBeat).toFixed(2));
    }

    // 3. Notice board step focus: smooth, stateless, nothing from later steps shown early
    const sf = state.stepFocus;
    if (sf) {
      const enter = smoothstep(0, 0.65, elapsed);
      const calmPulse = 0.84 + 0.16 * Math.sin(time * 2.4);

      if (curStep === 1) {
        // Step 1: focus on "First fault"; Step 2/3 indicators strictly hidden
        sf.firstRing.setAttribute('stroke', 'var(--sk-accent)');
        sf.firstRing.setAttribute('opacity', (enter * calmPulse).toFixed(3));
        sf.damageRing.setAttribute('opacity', '0');
        sf.arrowDot.setAttribute('opacity', '0');
        sf.contextFrame.setAttribute('opacity', '0');
      } else if (curStep === 2) {
        // Step 2: "Damage progresses" focus and arrow flow ease in; First fault softens to reference
        sf.firstRing.setAttribute('stroke', 'var(--sk-blue-line)');
        sf.firstRing.setAttribute('opacity', '0.55');
        sf.damageRing.setAttribute('opacity', (enter * calmPulse).toFixed(3));

        const uArrow = posMod(time * 0.65, 1);
        const ay = sf.arrowY0 + (sf.arrowY1 - sf.arrowY0) * uArrow;
        const aOp = enter * Math.sin(uArrow * Math.PI) * 0.95;
        sf.arrowDot.setAttribute('cx', sf.arrowX.toFixed(1));
        sf.arrowDot.setAttribute('cy', ay.toFixed(1));
        sf.arrowDot.setAttribute('opacity', aOp.toFixed(3));

        sf.contextFrame.setAttribute('opacity', '0');
      } else {
        // Step 3: both cards stand side-by-side in balanced context with unifying dashed frame
        sf.firstRing.setAttribute('stroke', 'var(--sk-accent)');
        sf.firstRing.setAttribute('opacity', (0.78 + 0.18 * Math.sin(time * 2.4)).toFixed(3));
        sf.damageRing.setAttribute('opacity', (0.78 + 0.18 * Math.sin(time * 2.4 + Math.PI * 0.6)).toFixed(3));

        const uArrow = posMod(time * 0.65, 1);
        const ay = sf.arrowY0 + (sf.arrowY1 - sf.arrowY0) * uArrow;
        const aOp = Math.sin(uArrow * Math.PI) * 0.92;
        sf.arrowDot.setAttribute('cx', sf.arrowX.toFixed(1));
        sf.arrowDot.setAttribute('cy', ay.toFixed(1));
        sf.arrowDot.setAttribute('opacity', aOp.toFixed(3));

        sf.contextFrame.setAttribute('opacity', (enter * 0.78).toFixed(3));
      }
    }
  }

  function dispose() {
    state = null;
  }

  return {
    setup: setup,
    step: step,
    draw: draw,
    dispose: dispose
  };
})());
