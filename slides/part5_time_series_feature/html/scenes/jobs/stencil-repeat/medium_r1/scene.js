Scene.register('stencil-repeat', {
  setup(api) {
    const root = api.slide;
    const q = (sel) => root.querySelector(sel);

    this.SPACING = 100;       // 100 px per motif spacing
    this.WHEEL_R = 14;        // wheel radius in px
    this.NUM_MOTIFS = 9;      // 9 alternating motifs (0..8)
    this.currentStep = 1;
    this.step2EntryU = 2;     // smooth hand-off spacing when entering step 2
    this.lastU = 0;

    // Hero moving assembly & wheels
    this.movingAssembly = q('#stencil-repeat-moving-assembly');
    this.wheels = [
      { el: q('#stencil-repeat-wheel-tl'), x: 232, y: 538 },
      { el: q('#stencil-repeat-wheel-tr'), x: 1008, y: 538 },
      { el: q('#stencil-repeat-wheel-bl'), x: 232, y: 718 },
      { el: q('#stencil-repeat-wheel-br'), x: 1008, y: 718 },
    ];
    this.handGroup = q('#stencil-repeat-hand-group');

    // Stencil motifs (outlines + flat amber halos)
    this.stencilMotifs = [];
    for (let i = 0; i < this.NUM_MOTIFS; i++) {
      const g = q('#stencil-repeat-sm-' + i);
      this.stencilMotifs.push({
        el: g,
        halo: g ? g.querySelector('.sm-halo') : null,
        stroke: g ? g.querySelector('.sm-stroke') : null,
        lastState: '',
      });
    }

    // Spacing gauge elements
    this.gaugePointer = q('#stencil-repeat-gauge-pointer');
    this.pointerHead = q('#stencil-repeat-pointer-head');
    this.gaugeFill = q('#stencil-repeat-gauge-fill');
    this.notches = [];
    for (let i = 0; i <= 6; i++) {
      const g = q('#stencil-repeat-notch-' + i);
      this.notches.push({
        el: g,
        tick: g ? g.querySelector('.notch-tick') : null,
        gem: g ? g.querySelector('.notch-gem') : null,
        lastVis: -1,
        lastLit: -1,
      });
    }

    // Quiet workshop motion: drying rack prints & ink ripple
    this.dryPrints = [
      { el: q('#stencil-repeat-dry-print-0'), x: 88, y: 400, amp: 2.6, freq: 1.15, phase: 0.0 },
      { el: q('#stencil-repeat-dry-print-1'), x: 148, y: 400, amp: 2.1, freq: 1.02, phase: 1.3 },
      { el: q('#stencil-repeat-dry-print-2'), x: 208, y: 400, amp: 2.8, freq: 1.24, phase: 2.5 },
      { el: q('#stencil-repeat-dry-print-3'), x: 268, y: 400, amp: 2.2, freq: 0.96, phase: 3.9 },
    ];
    this.inkRipple = q('#stencil-repeat-ink-ripple');
    this.stirStick = q('#stencil-repeat-stir-stick');

    this.lastPointerLit = -1;
  },

  // Smooth cubic ease-in-out
  easeInOut(s) {
    if (s <= 0) return 0;
    if (s >= 1) return 1;
    return s < 0.5 ? 4 * s * s * s : 1 - Math.pow(-2 * s + 2, 3) / 2;
  },

  // Evaluate a piecewise beat timeline: array of { dur, from, to }
  evalTimeline(tau, segments) {
    let acc = 0;
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      if (tau <= acc + seg.dur || i === segments.length - 1) {
        const local = Math.max(0, Math.min(1, (tau - acc) / seg.dur));
        const u = seg.from + (seg.to - seg.from) * this.easeInOut(local);
        const moving = seg.from !== seg.to && local > 0.02 && local < 0.98;
        const vel = seg.from === seg.to ? 0 : (seg.to - seg.from) * 6 * local * (1 - local) / seg.dur;
        return { u, moving, vel };
      }
      acc += seg.dur;
    }
    return { u: 0, moving: false, vel: 0 };
  },

  // Compute stencil spacing u in [0, 6] as pure function of (step, t, stepStarted)
  computeMotion(step, t, stepStarted) {
    const tau = Math.max(0, t - stepStarted);

    if (step === 1) {
      // Step 1: 0 -> 1 (mismatch halt) -> 2 (alignment halt), then gentle reset loop
      const cycle = 8.4;
      const cTau = tau % cycle;
      const segs = [
        { dur: 0.45, from: 0, to: 0 }, // brief rest at origin
        { dur: 0.85, from: 0, to: 1 }, // beat 1: slide to mismatch
        { dur: 1.05, from: 1, to: 1 }, // halt at odd spacing (star over circle)
        { dur: 0.85, from: 1, to: 2 }, // beat 2: slide to 1st alignment
        { dur: 3.40, from: 2, to: 2 }, // generous halt at even alignment (amber)
        { dur: 1.30, from: 2, to: 0 }, // smooth return to origin
        { dur: 0.50, from: 0, to: 0 }, // settle before next cycle
      ];
      return this.evalTimeline(cTau, segs);
    }

    // Step 2: starts seamlessly from step2EntryU (normally 2), marches 2->3->4->5->6,
    // then loops cleanly 0->1->2->3->4->5->6 forever.
    const startU = this.step2EntryU;
    const introSegs = [
      { dur: 0.40, from: startU, to: 2 }, // settle/blend onto spacing 2
      { dur: 0.85, from: 2, to: 3 },      // beat 3: mismatch
      { dur: 0.95, from: 3, to: 3 },      // halt at 3
      { dur: 0.85, from: 3, to: 4 },      // beat 4: 2nd repeat alignment
      { dur: 1.65, from: 4, to: 4 },      // halt at 4 (amber)
      { dur: 0.85, from: 4, to: 5 },      // beat 5: mismatch
      { dur: 0.95, from: 5, to: 5 },      // halt at 5
      { dur: 0.85, from: 5, to: 6 },      // beat 6: 3rd repeat alignment
      { dur: 2.00, from: 6, to: 6 },      // halt at 6 (amber)
      { dur: 1.75, from: 6, to: 0 },      // smooth return to start
    ];
    let introTotal = 0;
    for (let i = 0; i < introSegs.length; i++) introTotal += introSegs[i].dur;

    if (tau < introTotal) {
      return this.evalTimeline(tau, introSegs);
    }

    const loopSegs = [
      { dur: 0.55, from: 0, to: 0 },
      { dur: 0.85, from: 0, to: 1 },
      { dur: 0.90, from: 1, to: 1 },
      { dur: 0.85, from: 1, to: 2 },
      { dur: 1.50, from: 2, to: 2 },
      { dur: 0.85, from: 2, to: 3 },
      { dur: 0.90, from: 3, to: 3 },
      { dur: 0.85, from: 3, to: 4 },
      { dur: 1.50, from: 4, to: 4 },
      { dur: 0.85, from: 4, to: 5 },
      { dur: 0.90, from: 5, to: 5 },
      { dur: 0.85, from: 5, to: 6 },
      { dur: 1.90, from: 6, to: 6 },
      { dur: 1.75, from: 6, to: 0 },
    ];
    let loopTotal = 0;
    for (let i = 0; i < loopSegs.length; i++) loopTotal += loopSegs[i].dur;
    const lTau = (tau - introTotal) % loopTotal;
    return this.evalTimeline(lTau, loopSegs);
  },

  step(n, api) {
    const prev = this.currentStep;
    this.currentStep = n;
    if (n === 2) {
      // If advancing smoothly from Step 1, continue from current position;
      // if jumping directly to Step 2, start right at spacing 2.
      this.step2EntryU = (prev === 1 && this.lastU > 0.05) ? this.lastU : 2;
    } else {
      this.step2EntryU = 2;
    }
  },

  draw(api, t, dt) {
    const step = this.currentStep;
    const stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;

    // 1. Main movement: stencil sliding on rails
    const motion = this.computeMotion(step, t, stepStarted);
    const u = motion.u;
    this.lastU = u;
    const dx = u * this.SPACING;

    if (this.movingAssembly) {
      this.movingAssembly.setAttribute('transform', 'translate(' + dx.toFixed(2) + ', 0)');
    }

    // 2. Consequence: 4 flanged wheels rolling accurately on rails
    const wheelDeg = (dx / this.WHEEL_R) * (180 / Math.PI);
    for (let i = 0; i < this.wheels.length; i++) {
      const w = this.wheels[i];
      if (w.el) {
        w.el.setAttribute('transform', 'translate(' + w.x + ', ' + w.y + ') rotate(' + wheelDeg.toFixed(1) + ')');
      }
    }

    // 3. Hand natural push posture + subtle breathing
    if (this.handGroup) {
      const breatheY = Math.sin(t * 2.1) * 1.4;
      const pushLean = Math.max(-4, Math.min(4, motion.vel * 2.4));
      this.handGroup.setAttribute(
        'transform',
        'translate(1118, ' + (628 + breatheY).toFixed(2) + ') rotate(' + pushLean.toFixed(2) + ')'
      );
    }

    // 4. Alignment detection: even shifted spacings (2, 4, 6) light up amber
    const nearest = Math.round(u);
    const distToNearest = Math.abs(u - nearest);
    const isEvenRepeat = (nearest === 2 || nearest === 4 || nearest === 6) && distToNearest < 0.08;
    const alignStrength = isEvenRepeat ? (1 - distToNearest / 0.08) : 0;

    // Update stencil motif outlines (only overlapping pairs light up amber)
    for (let i = 0; i < this.stencilMotifs.length; i++) {
      const m = this.stencilMotifs[i];
      if (!m.stroke || !m.halo) continue;

      const fixedIdx = i + nearest;
      const overlaps = (fixedIdx >= 0 && fixedIdx < this.NUM_MOTIFS);
      const isLit = isEvenRepeat && overlaps;
      const isOverhang = (i + u > this.NUM_MOTIFS - 0.35);

      const stateKey = isLit ? 'lit' : (isOverhang ? 'over' : 'norm');
      if (m.lastState !== stateKey) {
        m.lastState = stateKey;
        if (isLit) {
          m.stroke.setAttribute('stroke', 'var(--sk-accent)');
          m.stroke.setAttribute('stroke-width', '5.8');
        } else if (isOverhang) {
          m.stroke.setAttribute('stroke', 'var(--sk-blue-line)');
          m.stroke.setAttribute('stroke-width', '4.2');
        } else {
          m.stroke.setAttribute('stroke', 'var(--sk-navy)');
          m.stroke.setAttribute('stroke-width', '4.8');
        }
      }

      // Smooth flat halo opacity pulse when aligned
      const haloOp = isLit ? (0.85 + 0.15 * Math.sin(t * 5.0)) * alignStrength : 0;
      m.halo.setAttribute('opacity', haloOp.toFixed(2));
    }

    // 5. Consequence: Spacing gauge under table edge (no numbers)
    if (this.gaugePointer) {
      this.gaugePointer.setAttribute('transform', 'translate(' + dx.toFixed(2) + ', 0)');
    }
    if (this.gaugeFill) {
      const fillW = Math.max(6, dx + 6);
      this.gaugeFill.setAttribute('width', fillW.toFixed(2));
      this.gaugeFill.setAttribute('fill', isEvenRepeat ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    }
    const pointerLit = isEvenRepeat ? 1 : 0;
    if (this.pointerHead && this.lastPointerLit !== pointerLit) {
      this.lastPointerLit = pointerLit;
      this.pointerHead.setAttribute('fill', pointerLit ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    }

    // Step-gated notches (notches 3..6 are hidden before Step 2)
    for (let i = 0; i <= 6; i++) {
      const n = this.notches[i];
      if (!n.el) continue;

      const visible = (i <= 2 || step >= 2) ? 1 : 0;
      if (n.lastVis !== visible) {
        n.lastVis = visible;
        n.el.setAttribute('opacity', visible ? '1' : '0');
      }

      if (i > 0 && visible) {
        const isEvenNotch = (i % 2 === 0);
        const reached = (u >= i - 0.08);
        const activeMatch = isEvenNotch && isEvenRepeat && nearest === i;
        const litState = activeMatch ? 2 : (reached && isEvenNotch ? 1 : 0);

        if (n.lastLit !== litState) {
          n.lastLit = litState;
          if (n.tick) {
            n.tick.setAttribute('stroke', litState === 2 ? 'var(--sk-accent)' : (isEvenNotch ? 'var(--sk-navy)' : 'var(--sk-blue-line)'));
          }
          if (n.gem) {
            if (litState === 2) {
              n.gem.setAttribute('fill', 'var(--sk-accent)');
              n.gem.setAttribute('stroke', 'var(--sk-navy)');
            } else if (litState === 1) {
              n.gem.setAttribute('fill', 'var(--sk-accent-soft)');
              n.gem.setAttribute('stroke', 'var(--sk-accent)');
            } else {
              n.gem.setAttribute('fill', 'var(--sk-pale-strong)');
              n.gem.setAttribute('stroke', 'var(--sk-navy)');
            }
          }
        }
      }
    }

    // 6. Quiet background workshop motion: hanging drying prints & ink pot meniscus
    for (let i = 0; i < this.dryPrints.length; i++) {
      const dp = this.dryPrints[i];
      if (dp.el) {
        const sway = Math.sin(t * dp.freq + dp.phase) * dp.amp;
        dp.el.setAttribute('transform', 'translate(' + dp.x + ', ' + dp.y + ') rotate(' + sway.toFixed(2) + ')');
      }
    }
    if (this.inkRipple) {
      const rx = Math.sin(t * 1.8) * 3.5;
      this.inkRipple.setAttribute('x1', (454 + rx).toFixed(1));
      this.inkRipple.setAttribute('x2', (484 + rx).toFixed(1));
    }
    if (this.stirStick) {
      const wob = Math.sin(t * 1.4 + 0.8) * 1.2;
      this.stirStick.setAttribute('transform', 'translate(476, 444) rotate(' + wob.toFixed(2) + ')');
    }
  },

  dispose() {
    this.movingAssembly = null;
    this.wheels = null;
    this.handGroup = null;
    this.stencilMotifs = null;
    this.gaugePointer = null;
    this.pointerHead = null;
    this.gaugeFill = null;
    this.notches = null;
    this.dryPrints = null;
    this.inkRipple = null;
    this.stirStick = null;
  },
});
