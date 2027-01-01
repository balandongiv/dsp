Scene.register('group-height', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const $ = (id) => root.querySelector('#group-height-' + id);

    const makeEl = (tag, attrs) => {
      const el = document.createElementNS(NS, tag);
      for (const k in attrs) el.setAttribute(k, String(attrs[k]));
      return el;
    };

    const safeBBox = (el) => {
      if (!el || typeof el.getBBox !== 'function') return null;
      try {
        const b = el.getBBox();
        return b && (b.width > 0 || b.height > 0) ? b : null;
      } catch (_) {
        return null;
      }
    };

    // 1. Populate static repeated museum hall details (never created in draw)
    const floorSeams = $('floor-seams');
    if (floorSeams) {
      floorSeams.textContent = '';
      const floorGroup = $('floor');
      const floorRect = floorGroup ? floorGroup.querySelector('rect') : null;
      const floorY = floorRect ? parseFloat(floorRect.getAttribute('y')) || 806 : 806;
      const floorH = floorRect ? parseFloat(floorRect.getAttribute('height')) || 58 : 58;
      const midY = floorY + Math.round(floorH * 0.48);

      floorSeams.appendChild(makeEl('line', {
        x1: 88, y1: midY, x2: 1832, y2: midY,
        stroke: 'var(--sk-pale-border)', 'stroke-width': '2', opacity: '0.55'
      }));

      for (let x = 140; x <= 1780; x += 164) {
        floorSeams.appendChild(makeEl('line', {
          x1: x, y1: floorY, x2: x, y2: midY,
          stroke: 'var(--sk-pale-border)', 'stroke-width': '2', opacity: '0.58'
        }));
      }
      for (let x = 222; x <= 1780; x += 164) {
        floorSeams.appendChild(makeEl('line', {
          x1: x, y1: midY, x2: x, y2: floorY + floorH,
          stroke: 'var(--sk-pale-border)', 'stroke-width': '2', opacity: '0.52'
        }));
      }
    }

    const railTicks = $('rail-ticks');
    if (railTicks) {
      const oldFine = railTicks.querySelectorAll('[data-gh-fine="1"]');
      for (let i = 0; i < oldFine.length; i++) oldFine[i].remove();

      const sampleLine = railTicks.querySelector('line');
      const y1 = sampleLine ? parseFloat(sampleLine.getAttribute('y1')) || 535 : 535;
      const y2 = sampleLine ? parseFloat(sampleLine.getAttribute('y2')) || 545 : 545;
      const tickStroke = sampleLine ? (sampleLine.getAttribute('stroke') || 'var(--sk-blue-line)') : 'var(--sk-blue-line)';
      const shortY2 = y1 + (y2 - y1) * 0.62;

      for (let x = 100; x <= 1820; x += 20) {
        if (x % 100 === 0) continue;
        railTicks.appendChild(makeEl('line', {
          x1: x, y1: y1, x2: x, y2: shortY2.toFixed(1),
          stroke: tickStroke, 'stroke-width': '1.6', opacity: '0.62',
          'data-gh-fine': '1'
        }));
      }
    }

    const buildPostTicks = (groupEl, postX) => {
      if (!groupEl) return;
      groupEl.textContent = '';
      for (let y = 450; y <= 780; y += 10) {
        if (Math.abs(y - 530) < 12) continue;
        const major = (y - 530) % 50 === 0;
        groupEl.appendChild(makeEl('line', {
          x1: major ? postX - 8 : postX - 5,
          y1: y,
          x2: major ? postX + 4 : postX + 1,
          y2: y,
          stroke: major ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
          'stroke-width': major ? '2.2' : '1.4',
          opacity: major ? '0.78' : '0.52'
        }));
      }
    };
    buildPostTicks($('post1-ticks'), 900);
    buildPostTicks($('post2-ticks'), 1410);

    // 2. Cache walker DOM references and compute exact joint pivots from bounding boxes
    const walkerSpecs = [
      { id: 'g2w1', height: 292, phase: 0.25, breathFreq: 0.31, breathPhase: 0.4, lean: 1.5, strideScale: 1.00 },
      { id: 'g2w2', height: 286, phase: 1.85, breathFreq: 0.35, breathPhase: 1.9, lean: 1.3, strideScale: 0.96 },
      { id: 'g2w3', height: 314, phase: 3.30, breathFreq: 0.29, breathPhase: 3.1, lean: 1.6, strideScale: 1.02 },
      { id: 'g2w4', height: 290, phase: 4.95, breathFreq: 0.33, breathPhase: 4.6, lean: 1.4, strideScale: 0.98 },
      { id: 'g1w1', height: 272, phase: 0.80, breathFreq: 0.36, breathPhase: 1.1, lean: 1.5, strideScale: 0.95 },
      { id: 'g1w2', height: 266, phase: 2.40, breathFreq: 0.34, breathPhase: 2.7, lean: 1.3, strideScale: 0.94 },
      { id: 'g1w3', height: 360, phase: 4.05, breathFreq: 0.26, breathPhase: 0.2, lean: 1.8, strideScale: 1.06 },
      { id: 'g1w4', height: 276, phase: 5.55, breathFreq: 0.32, breathPhase: 3.9, lean: 1.4, strideScale: 0.96 }
    ];

    const walkers = walkerSpecs.map((spec) => {
      const legBack = $(spec.id + '-leg-back');
      const legFront = $(spec.id + '-leg-front');
      const armBack = $(spec.id + '-arm-back');
      const armFront = $(spec.id + '-arm-front');
      const body = $(spec.id + '-body');
      const shadow = $(spec.id + '-shadow');

      const lbBox = safeBBox(legBack);
      const lfBox = safeBBox(legFront);
      const abBox = safeBBox(armBack);
      const afBox = safeBBox(armFront);

      const fallbackHipY = -Math.round(spec.height * 0.45);
      const fallbackShY = -Math.round(spec.height * 0.74);

      const clampX = (val, limit) => Math.max(-limit, Math.min(limit, val));

      return {
        id: spec.id,
        height: spec.height,
        phase: spec.phase,
        breathFreq: spec.breathFreq,
        breathPhase: spec.breathPhase,
        lean: spec.lean,
        strideScale: spec.strideScale,
        legBack,
        legFront,
        armBack,
        armFront,
        body,
        shadow,
        baseShadowRx: shadow ? parseFloat(shadow.getAttribute('rx')) || 40 : 40,
        hipBackX: lbBox ? clampX(lbBox.x + lbBox.width * 0.5, 16) : -2,
        hipBackY: lbBox ? lbBox.y + 8 : fallbackHipY,
        hipFrontX: lfBox ? clampX(lfBox.x + lfBox.width * 0.5, 16) : 2,
        hipFrontY: lfBox ? lfBox.y + 8 : fallbackHipY,
        shBackX: abBox ? clampX(abBox.x + abBox.width * 0.5, 18) : 4,
        shBackY: abBox ? abBox.y + 10 : fallbackShY,
        shFrontX: afBox ? clampX(afBox.x + afBox.width * 0.45, 18) : -4,
        shFrontY: afBox ? afBox.y + 10 : fallbackShY,
        torsoPivotY: lfBox ? lfBox.y + 8 : fallbackHipY,
        bodyDy: 0
      };
    });

    const scarf = $('g1w3-scarf');
    const scarfBox = safeBBox(scarf);
    const scarfPivotX = scarfBox ? scarfBox.x + scarfBox.width - 4 : -10;
    const scarfPivotY = scarfBox ? scarfBox.y + 6 : -294;

    this._s = {
      step: 1,
      stepStartedLocal: 0,
      hasStepped: false,
      lastT: 0,
      lastDx: -240,
      step1FromDx: -240,
      step2FromDx: 0,

      group1: $('group-1'),
      group2: $('group-2'),
      walkers,
      g1w3: walkers[6],
      g2w3: walkers[2],
      scarf,
      scarfPivotX,
      scarfPivotY,

      plantLeaves: $('plant-leaves'),
      leafL: $('leaf-l'),
      leafC: $('leaf-c'),
      leafR: $('leaf-r'),

      post2: $('post-2'),
      railGuide: $('rail-guide'),

      post1Bead: $('post1-bead'),
      bracket1: $('bracket-1'),
      bracketG2: $('bracket-g2'),
      labelTallest1: $('label-tallest-1'),
      labelTallestG2: $('label-tallest-g2'),

      overlays2: $('overlays-2'),
      post2Bead: $('post2-bead'),
      bracket2: $('bracket-2'),
      labelTallest2: $('label-tallest-2'),

      cache: new Map()
    };

    // Enforce initial Step-1 visibility immediately
    const s = this._s;
    if (s.post2) s.post2.setAttribute('opacity', '0');
    if (s.overlays2) s.overlays2.setAttribute('opacity', '0');
    if (s.bracketG2) s.bracketG2.setAttribute('opacity', '0');
  },

  step(n, api) {
    const s = this._s;
    if (!s) return;

    const targetStep = n >= 2 ? 2 : 1;
    const prevStep = s.step;

    if (targetStep === 1) {
      s.step1FromDx = -240;
      s.lastDx = -240;
    } else if (targetStep === 2) {
      // Smoothly continue from current position if advancing from Step 1,
      // or start from the Step-1 sightline (dx = 0) if jumped directly to Step 2.
      s.step2FromDx = (s.hasStepped && prevStep === 1) ? s.lastDx : 0;
    }

    s.step = targetStep;
    s.hasStepped = true;
    s.stepStartedLocal = (api && typeof api.stepStarted === 'number') ? api.stepStarted : s.lastT;
  },

  draw(api, t, dt) {
    const s = this._s;
    if (!s) return;
    s.lastT = t;

    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const smoothstep = (e0, e1, x) => {
      const u = clamp((x - e0) / (e1 - e0), 0, 1);
      return u * u * (3 - 2 * u);
    };
    const smootherstep = (u) => {
      const c = clamp(u, 0, 1);
      return c * c * c * (c * (c * 6 - 15) + 10);
    };
    const smootherstepDeriv = (u) => {
      const c = clamp(u, 0, 1);
      return 30 * c * c * (c - 1) * (c - 1);
    };

    const setAttr = (el, name, val) => {
      if (!el) return;
      let m = s.cache.get(el);
      if (!m) {
        m = Object.create(null);
        s.cache.set(el, m);
      }
      if (m[name] !== val) {
        m[name] = val;
        el.setAttribute(name, val);
      }
    };

    const started = (api && typeof api.stepStarted === 'number') ? api.stepStarted : s.stepStartedLocal;
    const elapsed = Math.max(0, t - started);

    // 1. Compute shared horizontal travel dx and instantaneous walking speed
    const STEP1_DUR = 2.6;
    const STEP2_DUR = 4.6;
    const DX_STEP1 = 0;
    const DX_STEP2 = 510; // Shifts g2w3 (390->900 at Post 1) and g1w3 (900->1410 at Post 2)

    let dx = 0;
    let speed = 0;

    if (s.step === 1) {
      const u = clamp(elapsed / STEP1_DUR, 0, 1);
      const p = 1 - Math.pow(1 - u, 2.2);
      const dpdu = 2.2 * Math.pow(1 - u, 1.2);
      const span = DX_STEP1 - s.step1FromDx;
      dx = s.step1FromDx + span * p;
      speed = u < 1 ? (span * dpdu) / STEP1_DUR : 0;
    } else {
      const u = clamp(elapsed / STEP2_DUR, 0, 1);
      const p = smootherstep(u);
      const dpdu = smootherstepDeriv(u);
      const span = DX_STEP2 - s.step2FromDx;
      dx = s.step2FromDx + span * p;
      speed = u < 1 ? (span * dpdu) / STEP2_DUR : 0;
    }

    s.lastDx = dx;

    const groupTx = 'translate(' + dx.toFixed(2) + ',0)';
    setAttr(s.group1, 'transform', groupTx);
    setAttr(s.group2, 'transform', groupTx);

    // 2. Animate all 8 walkers: planted bipedal stride while moving + natural breathing at rest
    const STRIDE_LEN = 126; // px per full 2-step gait cycle
    const walkAmp = smoothstep(2, 42, speed);
    const speedNorm = clamp(speed / 110, 0, 1);

    for (let i = 0; i < s.walkers.length; i++) {
      const w = s.walkers[i];
      const stridePhase = (dx * (Math.PI * 2 / STRIDE_LEN)) * w.strideScale + w.phase;
      const sinP = Math.sin(stridePhase);
      const cos2P = Math.cos(2 * stridePhase);

      // Independent quiet breathing & subtle weight shift (always active)
      const breathWave = Math.sin(t * Math.PI * 2 * w.breathFreq + w.breathPhase);
      const swayWave = Math.sin(t * Math.PI * 2 * (w.breathFreq * 0.55) + w.breathPhase + 1.3);

      // Stride bob: highest at mid-stance (cos2P = +1), dips softly at max stride (cos2P = -1)
      const strideBob = -3.4 * cos2P * walkAmp;
      const restBreath = -1.25 * breathWave * (1 - 0.6 * walkAmp);
      const bodyDy = strideBob + restBreath;
      w.bodyDy = bodyDy;

      // Leg swings around hip pivots (positive deg swings foot left/back, negative swings right/forward)
      const travel = dx + w.phase * STRIDE_LEN / (2 * Math.PI);
      const stride = STRIDE_LEN / w.strideScale;
      const plantedLeg = (hipX, hipY, phaseOffset) => {
        const cycle = travel / stride + phaseOffset;
        const phase = cycle - Math.floor(cycle);
        const swing = Math.max(0, 2 * phase - 1);
        const stanceX = stride * (0.25 - phase);
        const swingX = stride * smoothstep(0, 1, swing);
        const offset = (stanceX + swingX) * walkAmp;
        const legLength = -hipY;
        const angle = -Math.asin(offset / legLength);
        const lift = 13 * Math.sin(Math.PI * swing) * walkAmp;
        const floorCorrection = legLength * (1 - Math.cos(angle));
        return 'translate(0,' + (floorCorrection - lift).toFixed(2) + ') rotate(' +
          (angle * 180 / Math.PI).toFixed(2) + ',' + hipX.toFixed(1) + ',' + hipY.toFixed(1) + ')';
      };

      // Counter-phase arm swings around shoulder pivots
      const armSwing = 11.5 * walkAmp * sinP;
      const frontArmDeg = armSwing + breathWave * 0.9 * (1 - walkAmp);
      const backArmDeg = -armSwing - breathWave * 0.8 * (1 - walkAmp);

      // Subtle forward walking lean + gentle breathing tilt
      const leanDeg = w.lean * speedNorm + swayWave * 0.45 * (1 - walkAmp);

      setAttr(
        w.legFront,
        'transform',
        plantedLeg(w.hipFrontX, w.hipFrontY, 0)
      );
      setAttr(
        w.legBack,
        'transform',
        plantedLeg(w.hipBackX, w.hipBackY, 0.5)
      );
      setAttr(
        w.armBack,
        'transform',
        'translate(0,' + bodyDy.toFixed(2) + ') rotate(' + backArmDeg.toFixed(2) + ',' + w.shBackX.toFixed(1) + ',' + w.shBackY.toFixed(1) + ')'
      );
      setAttr(
        w.body,
        'transform',
        'translate(0,' + bodyDy.toFixed(2) + ') rotate(' + leanDeg.toFixed(2) + ',0,' + w.torsoPivotY.toFixed(1) + ')'
      );
      setAttr(
        w.armFront,
        'transform',
        'rotate(' + frontArmDeg.toFixed(2) + ',' + w.shFrontX.toFixed(1) + ',' + w.shFrontY.toFixed(1) + ')'
      );

      // Ground shadow subtly widens during stride spread
      const shadowRx = w.baseShadowRx * (1 + 0.13 * walkAmp * Math.abs(sinP));
      setAttr(w.shadow, 'rx', shadowRx.toFixed(2));
    }

    // 3. Quiet ambient motions: tall walker's scarf flutter + museum plant foliage sway
    if (s.scarf) {
      const breeze = Math.sin(t * 2.1) * 2.4 + Math.sin(t * 3.7 + 0.8) * 1.1;
      const walkDraft = speedNorm * (5.5 + Math.sin(t * 7.2) * 2.2);
      const scarfDeg = breeze + walkDraft;
      setAttr(
        s.scarf,
        'transform',
        'rotate(' + scarfDeg.toFixed(2) + ',' + s.scarfPivotX.toFixed(1) + ',' + s.scarfPivotY.toFixed(1) + ')'
      );
    }

    if (s.plantLeaves) {
      const crownSway = Math.sin(t * 0.92) * 1.8 + Math.sin(t * 1.65 + 1.1) * 0.55;
      setAttr(s.plantLeaves, 'transform', 'rotate(' + crownSway.toFixed(2) + ',0,-72)');
      setAttr(s.leafL, 'transform', 'rotate(' + (Math.sin(t * 1.35 + 0.5) * 1.6).toFixed(2) + ',0,-72)');
      setAttr(s.leafC, 'transform', 'rotate(' + (Math.sin(t * 1.15 + 2.1) * 1.1).toFixed(2) + ',0,-72)');
      setAttr(s.leafR, 'transform', 'rotate(' + (Math.sin(t * 1.48 + 3.4) * 1.7).toFixed(2) + ',0,-72)');
    }

    // 4. Sightline measurements, caliper brackets & 'Tallest head' labels
    const g1TallX = 900 + dx;
    const g2TallX = 390 + dx;

    // Proximity windows around Post 1 (x=900) and Post 2 (x=1410)
    const g1AtPost1 = 1 - smoothstep(22, 96, Math.abs(g1TallX - 900));
    const g2AtPost1 = s.step === 1
      ? g1AtPost1 : 1 - smoothstep(22, 96, Math.abs(g2TallX - 900));
    const g1AtPost2 = s.step >= 2 ? (1 - smoothstep(22, 96, Math.abs(g1TallX - 1410))) : 0;

    // Helper: lock bracket bottom strictly to rail y=530 while top jaw tracks head height
    const bracketTransform = (overshootPx, bodyDy, reveal) => {
      const grow = 0.25 + 0.75 * smoothstep(0, 1, reveal);
      const track = (overshootPx - bodyDy) / overshootPx;
      const sy = Math.max(0.15, grow * track);
      return 'translate(0,530) scale(1,' + sy.toFixed(4) + ') translate(0,-530)';
    };

    const beadPulse = 1 + 0.08 * Math.sin(t * 2.6);

    // Post 1 overlays (active in Step 1 for Group 1, switches to Group 2 in Step 2)
    setAttr(s.bracket1, 'opacity', g1AtPost1.toFixed(3));
    if (g1AtPost1 > 0.005) {
      setAttr(s.bracket1, 'transform', 'translate(' + (g1TallX - 900).toFixed(2) + ',0) ' +
        bracketTransform(64, s.g1w3.bodyDy, g1AtPost1));
    }

    setAttr(s.bracketG2, 'opacity', g2AtPost1.toFixed(3));
    if (g2AtPost1 > 0.005) {
      setAttr(s.bracketG2, 'transform', 'translate(' + (g2TallX - 900).toFixed(2) + ',0) ' +
        bracketTransform(18, s.g2w3.bodyDy, g2AtPost1));
    }

    const post1Active = Math.max(g1AtPost1, g2AtPost1);
    setAttr(s.labelTallest1, 'opacity', (s.step === 1 ? g1AtPost1 : post1Active).toFixed(3));
    setAttr(s.labelTallestG2, 'opacity', (s.step === 1 ? g2AtPost1 : 0).toFixed(3));
    setAttr(s.labelTallestG2, 'transform', 'translate(-456,-23)');

    const bead1Scale = 0.78 + 0.22 * post1Active * beadPulse;
    setAttr(
      s.post1Bead,
      'transform',
      'translate(900,530) scale(' + bead1Scale.toFixed(3) + ') translate(-900,-530)'
    );
    setAttr(s.post1Bead, 'opacity', (0.45 + 0.55 * post1Active).toFixed(3));

    // Post 2 & Step-2 overlays: strictly invisible (opacity 0) in Step 1
    if (s.step < 2) {
      setAttr(s.post2, 'opacity', '0');
      setAttr(s.overlays2, 'opacity', '0');
    } else {
      const post2Fade = smoothstep(0, 0.65, elapsed);
      setAttr(s.post2, 'opacity', post2Fade.toFixed(3));

      const ov2Alpha = post2Fade * g1AtPost2;
      setAttr(s.overlays2, 'opacity', ov2Alpha.toFixed(3));

      if (ov2Alpha > 0.005) {
        setAttr(s.bracket2, 'transform', bracketTransform(64, s.g1w3.bodyDy, g1AtPost2));
        setAttr(s.labelTallest2, 'opacity', g1AtPost2.toFixed(3));
        const bead2Scale = 0.78 + 0.22 * g1AtPost2 * (1 + 0.08 * Math.sin(t * 2.6 + 1.4));
        setAttr(
          s.post2Bead,
          'transform',
          'translate(1410,530) scale(' + bead2Scale.toFixed(3) + ') translate(-1410,-530)'
        );
      }
    }

    // Subtle steady breathing on the shared horizontal sightline hair-line
    const guideOp = 0.44 + 0.07 * Math.sin(t * 1.4);
    setAttr(s.railGuide, 'opacity', guideOp.toFixed(3));
  },

  dispose() {
    if (this._s && this._s.cache) {
      this._s.cache.clear();
    }
    this._s = null;
  }
});
