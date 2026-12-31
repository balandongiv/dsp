Scene.register('why-on-sensor', {
  _els: null,
  _step: 1,
  _stepStarted: 0,
  _sampleStates: null,

  _clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  },

  _easeOut(p) {
    const u = this._clamp(p, 0, 1);
    return 1 - Math.pow(1 - u, 3);
  },

  _springPath(xStart, xEnd, cy, coils, amp) {
    const lead = 6;
    const bStart = xStart + lead;
    const bEnd = xEnd - lead;
    const span = Math.max(12, bEnd - bStart);
    const total = coils * 2;
    let d = 'M' + xStart.toFixed(1) + ' ' + cy + ' H' + bStart.toFixed(1);
    for (let i = 0; i < total; i++) {
      const xm = bStart + (span * (i + 0.5)) / total;
      const ym = cy + (i % 2 === 0 ? -amp : amp);
      const xe = bStart + (span * (i + 1)) / total;
      d += ' L' + xm.toFixed(1) + ' ' + ym.toFixed(1) + ' L' + xe.toFixed(1) + ' ' + cy;
    }
    return d + ' H' + xEnd.toFixed(1);
  },

  _flexPath(ax, ay, mx, my) {
    const midY = ay + (my - ay) * 0.5;
    const sx = ax.toFixed(1);
    const ex = mx.toFixed(1);
    return (
      'M' + sx + ' ' + ay +
      ' V' + midY.toFixed(1) +
      ' H' + ex +
      ' V' + my
    );
  },

  _setReveal(el, alpha) {
    if (!el) return;
    const clamped = this._clamp(alpha, 0, 1);
    el.setAttribute('opacity', clamped.toFixed(3));
    el.setAttribute('visibility', clamped > 0.005 ? 'visible' : 'hidden');
  },

  _waveY(u) {
    return 736 - 42 * Math.sin(u * 6 * Math.PI);
  },

  setup(api) {
    const s = api.slide;
    const q = (id) => s.querySelector('#why-on-sensor-' + id);

    const sampleNodes = [];
    const sampleGroup = q('trace-samples');
    if (sampleGroup) {
      const circles = sampleGroup.querySelectorAll('circle');
      for (let i = 0; i < circles.length; i++) {
        sampleNodes.push({
          el: circles[i],
          cx: parseFloat(circles[i].getAttribute('cx')),
          u: (parseFloat(circles[i].getAttribute('cx')) - 140) / 396,
        });
      }
    }

    this._els = {
      carriage: q('carriage'),
      mountShadow: q('mount-shadow'),
      springLT: q('spring-lt'),
      springLB: q('spring-lb'),
      springRT: q('spring-rt'),
      springRB: q('spring-rb'),
      arrowLeft: q('arrow-left'),
      arrowRight: q('arrow-right'),
      proofMass: q('proof-mass'),
      flexTL: q('flex-tl'),
      flexTR: q('flex-tr'),
      flexBL: q('flex-bl'),
      flexBR: q('flex-br'),
      cursorGroup: q('cursor-group'),
      cursorDot: q('cursor-dot'),
      windowFocus: q('window-focus'),
      step3Link: q('step3-link'),
      step3Dash: q('step3-dash'),
      clockPulse: q('clock-pulse'),
      wakeRoute: q('wake-route'),
      routeDash: q('route-dash'),
      routeDot1: q('route-dot-1'),
      routeDot2: q('route-dot-2'),
      hostBar1: q('host-bar-1'),
      hostBar2: q('host-bar-2'),
      hostBar3: q('host-bar-3'),
      tn0: q('tn-0'),
      tn1: q('tn-1'),
      tn2: q('tn-2'),
      tl0: q('tl-0'),
      tl1: q('tl-1'),
      tl2: q('tl-2'),
      tl3: q('tl-3'),
      te01: q('te-01'),
      te02: q('te-02'),
      te10: q('te-10'),
      te11: q('te-11'),
      te20: q('te-20'),
      te21: q('te-21'),
      samples: sampleNodes,
    };

    // Add quiet fine PCB stitch vias along bottom/top edges once at setup
    const pcbGroup = q('pcb');
    if (pcbGroup) {
      const ns = 'http://www.w3.org/2000/svg';
      const viaCoords = [
        [776, 540], [820, 540], [1004, 540], [1208, 540],
        [1364, 540], [1640, 540], [1268, 558], [1346, 558],
        [1276, 738], [1372, 738], [1632, 738],
      ];
      for (let i = 0; i < viaCoords.length; i++) {
        const c = document.createElementNS(ns, 'circle');
        c.setAttribute('cx', String(viaCoords[i][0]));
        c.setAttribute('cy', String(viaCoords[i][1]));
        c.setAttribute('r', '3.5');
        c.setAttribute('fill', 'var(--sk-card)');
        c.setAttribute('stroke', 'var(--sk-pale-border)');
        c.setAttribute('stroke-width', '2');
        pcbGroup.appendChild(c);
      }
    }

    this._step = 1;
    this._stepStarted = api.stepStarted || 0;
    this.step(1, api);
  },

  step(n, api) {
    this._step = this._clamp(Math.round(n || 1), 1, 3);
    this._stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;

    if (!this._els) return;
    if (this._step < 2) {
      this._setReveal(this._els.wakeRoute, 0);
      this._setReveal(this._els.windowFocus, 0);
      this._setReveal(this._els.step3Link, 0);
      this._resetTreeAppearance();
    } else if (this._step === 2) {
      this._setReveal(this._els.windowFocus, 0);
      this._setReveal(this._els.step3Link, 0);
      this._resetTreeAppearance();
    }
  },

  _resetTreeAppearance() {
    const e = this._els;
    if (!e) return;
    const decNodes = [e.tn0, e.tn1, e.tn2];
    for (let i = 0; i < decNodes.length; i++) {
      if (!decNodes[i]) continue;
      decNodes[i].setAttribute('fill', 'var(--sk-pale-strong)');
      decNodes[i].setAttribute('stroke', 'var(--sk-navy)');
    }
    const leaves = [e.tl0, e.tl1, e.tl2, e.tl3];
    for (let i = 0; i < leaves.length; i++) {
      if (!leaves[i]) continue;
      leaves[i].setAttribute('fill', 'var(--sk-blue-mid)');
      leaves[i].setAttribute('stroke', 'var(--sk-navy)');
    }
    const edges = [e.te01, e.te02, e.te10, e.te11, e.te20, e.te21];
    for (let i = 0; i < edges.length; i++) {
      if (!edges[i]) continue;
      edges[i].setAttribute('stroke', 'var(--sk-navy)');
    }
  },

  _applyTreePulse(e, phase, strength) {
    // Calm top-to-bottom symmetric evaluation ripple (root -> children -> leaves)
    const rootOn = strength > 0.05 && phase < 0.42;
    const midOn = strength > 0.05 && phase >= 0.28 && phase < 0.72;
    const leafOn = strength > 0.05 && phase >= 0.56 && phase < 0.94;

    if (e.tn0) {
      e.tn0.setAttribute('fill', rootOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
      e.tn0.setAttribute('stroke', rootOn ? 'var(--sk-accent)' : 'var(--sk-navy)');
    }
    const midFill = midOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)';
    const midStroke = midOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.tn1) {
      e.tn1.setAttribute('fill', midFill);
      e.tn1.setAttribute('stroke', midStroke);
    }
    if (e.tn2) {
      e.tn2.setAttribute('fill', midFill);
      e.tn2.setAttribute('stroke', midStroke);
    }
    const eTopStroke = midOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.te01) e.te01.setAttribute('stroke', eTopStroke);
    if (e.te02) e.te02.setAttribute('stroke', eTopStroke);

    const leafFill = leafOn ? 'var(--sk-accent-soft)' : 'var(--sk-blue-mid)';
    const leafStroke = leafOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.tl0) {
      e.tl0.setAttribute('fill', leafFill);
      e.tl0.setAttribute('stroke', leafStroke);
    }
    if (e.tl1) {
      e.tl1.setAttribute('fill', leafFill);
      e.tl1.setAttribute('stroke', leafStroke);
    }
    if (e.tl2) {
      e.tl2.setAttribute('fill', leafFill);
      e.tl2.setAttribute('stroke', leafStroke);
    }
    if (e.tl3) {
      e.tl3.setAttribute('fill', leafFill);
      e.tl3.setAttribute('stroke', leafStroke);
    }
    const eBotStroke = leafOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.te10) e.te10.setAttribute('stroke', eBotStroke);
    if (e.te11) e.te11.setAttribute('stroke', eBotStroke);
    if (e.te20) e.te20.setAttribute('stroke', eBotStroke);
    if (e.te21) e.te21.setAttribute('stroke', eBotStroke);
  },

  draw(api, t, dt) {
    const e = this._els;
    if (!e) return;

    const time = Math.max(0, t || 0);
    const omega = Math.PI; // 2.0 s oscillation period
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : this._stepStarted;
    const elapsed = Math.max(0, time - stepStarted);
    const instantInit = time === 0 && elapsed === 0;
    const revealEase = instantInit ? 1 : this._easeOut(elapsed / 0.5);

    // 1. Main shaker mount horizontal oscillation about center x = 1208
    const dx = 16 * Math.sin(omega * time);
    if (e.carriage) {
      e.carriage.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');
    }
    if (e.mountShadow) {
      e.mountShadow.setAttribute('cx', (1208 + dx * 0.25).toFixed(2));
    }

    // Left and right helical coil springs dynamically compress and extend
    const leftEnd = 716 + dx;
    const rightStart = 1700 + dx;
    if (e.springLT) e.springLT.setAttribute('d', this._springPath(656, leftEnd, 616, 6, 13));
    if (e.springLB) e.springLB.setAttribute('d', this._springPath(656, leftEnd, 696, 6, 13));
    if (e.springRT) e.springRT.setAttribute('d', this._springPath(rightStart, 1760, 616, 6, 13));
    if (e.springRB) e.springRB.setAttribute('d', this._springPath(rightStart, 1760, 696, 6, 13));

    // Gentle sway on equilibrium double arrows above spring bays
    const arrowShift = 3.5 * Math.sin(omega * time);
    if (e.arrowLeft) {
      e.arrowLeft.setAttribute('transform', 'translate(' + arrowShift.toFixed(2) + ' 0)');
    }
    if (e.arrowRight) {
      e.arrowRight.setAttribute('transform', 'translate(' + arrowShift.toFixed(2) + ' 0)');
    }

    // 2. MEMS proof mass inertial lag relative to moving sensor package
    // Driven base motion: x_b = 16 sin(wt); mass lags by phase phi = 0.58 rad
    const massAbs = 13.2 * Math.sin(omega * time - 0.58);
    const rel = this._clamp(massAbs - dx, -8.5, 8.5);
    if (e.proofMass) {
      e.proofMass.setAttribute('transform', 'translate(' + rel.toFixed(2) + ' 0)');
    }
    // Folded serpentine suspension flexures stay anchored at both ends
    if (e.flexTL) e.flexTL.setAttribute('d', this._flexPath(834, 579, 864 + rel, 594));
    if (e.flexTR) e.flexTR.setAttribute('d', this._flexPath(954, 579, 924 + rel, 594));
    if (e.flexBL) e.flexBL.setAttribute('d', this._flexPath(834, 699, 864 + rel, 684));
    if (e.flexBR) e.flexBR.setAttribute('d', this._flexPath(954, 699, 924 + rel, 684));

    // 3. Schematic trace cursor advances steadily right across 3 cycles in 6.0 s
    const sweepPeriod = 6.0;
    const u = (time % sweepPeriod) / sweepPeriod;
    const cx = 140 + 396 * u;
    const cy = this._waveY(u);
    let cursorAlpha = 1;
    if (u < 0.04) cursorAlpha = u / 0.04;
    else if (u > 0.96) cursorAlpha = (1 - u) / 0.04;
    if (e.cursorGroup) {
      e.cursorGroup.setAttribute('transform', 'translate(' + cx.toFixed(2) + ' 0)');
      e.cursorGroup.setAttribute('opacity', cursorAlpha.toFixed(3));
    }
    if (e.cursorDot) {
      e.cursorDot.setAttribute('cy', cy.toFixed(2));
    }

    // Highlight fixed window sample dots smoothly as the cursor passes each sample
    for (let i = 0; i < e.samples.length; i++) {
      const s = e.samples[i];
      const delta = u - s.u;
      if (delta >= -0.008 && delta <= 0.14) {
        const hit = delta < 0 ? 1 : 1 - delta / 0.14;
        const r = 4 + 2.4 * hit;
        s.el.setAttribute('r', r.toFixed(2));
        s.el.setAttribute('fill', hit > 0.55 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
        s.el.setAttribute('stroke', hit > 0.55 ? 'var(--sk-accent)' : 'var(--sk-navy)');
      } else {
        s.el.setAttribute('r', '4');
        s.el.setAttribute('fill', 'var(--sk-card)');
        s.el.setAttribute('stroke', 'var(--sk-blue-line)');
      }
    }

    // 4. Quiet ambient PCB clock bus pulse and Host processor breathing bars
    if (e.clockPulse) {
      const clkOff = -((time * 36) % 36);
      e.clockPulse.setAttribute('stroke-dashoffset', clkOff.toFixed(1));
    }
    if (e.hostBar1) {
      e.hostBar1.setAttribute('opacity', (0.35 + 0.35 * (0.5 + 0.5 * Math.sin(time * 2.1))).toFixed(3));
    }
    if (e.hostBar2) {
      e.hostBar2.setAttribute('opacity', (0.35 + 0.35 * (0.5 + 0.5 * Math.sin(time * 2.7 + 1.4))).toFixed(3));
    }
    if (e.hostBar3) {
      e.hostBar3.setAttribute('opacity', (0.35 + 0.35 * (0.5 + 0.5 * Math.sin(time * 1.8 + 2.9))).toFixed(3));
    }

    // 5. Step 2+: calm available dashed route between Decision tree and Host processor
    const routeAlpha = this._step >= 2 ? (this._step === 2 ? revealEase : 1) : 0;
    this._setReveal(e.wakeRoute, routeAlpha);
    if (routeAlpha > 0.01) {
      const dashOff = -((time * 26) % 22);
      if (e.routeDash) {
        e.routeDash.setAttribute('stroke-dashoffset', dashOff.toFixed(1));
      }
      const p1 = (time * 0.42) % 1;
      const p2 = (time * 0.42 + 0.5) % 1;
      if (e.routeDot1) {
        const x1 = 1170 + 216 * p1;
        const a1 = Math.sin(p1 * Math.PI);
        e.routeDot1.setAttribute('cx', x1.toFixed(1));
        e.routeDot1.setAttribute('opacity', (a1 * routeAlpha).toFixed(3));
      }
      if (e.routeDot2) {
        const x2 = 1170 + 216 * p2;
        const a2 = Math.sin(p2 * Math.PI);
        e.routeDot2.setAttribute('cx', x2.toFixed(1));
        e.routeDot2.setAttribute('opacity', (a2 * routeAlpha).toFixed(3));
      }
    }

    // 6. Step 3: window emphasis + die-internal MEMS-to-tree route + calm tree ripple
    const step3Alpha = this._step >= 3 ? revealEase : 0;
    this._setReveal(e.windowFocus, step3Alpha);
    this._setReveal(e.step3Link, step3Alpha);
    if (step3Alpha > 0.01) {
      if (e.step3Dash) {
        const s3Off = -((time * 24) % 15);
        e.step3Dash.setAttribute('stroke-dashoffset', s3Off.toFixed(1));
      }
      const treePhase = (time % 2.0) / 2.0;
      this._applyTreePulse(e, treePhase, step3Alpha);
    } else if (this._step < 3) {
      this._resetTreeAppearance();
    }
  },

  dispose() {
    this._els = null;
    this._sampleStates = null;
  },
});
