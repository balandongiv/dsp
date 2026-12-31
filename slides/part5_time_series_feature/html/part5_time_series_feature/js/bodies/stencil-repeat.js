Scene.register('stencil-repeat', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#' + id);

    this.refs = {
      carriage: q('stencil-repeat-carriage'),
      matchHalos: q('stencil-repeat-match-halos'),
      amberOutlines: q('stencil-repeat-amber-outlines'),
      matchTicks: q('stencil-repeat-match-ticks'),
      gaugeFill: q('stencil-repeat-gauge-fill'),
      gaugeFillAmber: q('stencil-repeat-gauge-fill-amber'),
      handRig: q('stencil-repeat-hand-rig'),
      forearm: q('stencil-repeat-forearm'),
      hand: q('stencil-repeat-hand'),
      spokes: [
        q('stencil-repeat-spokes-0'),
        q('stencil-repeat-spokes-1'),
        q('stencil-repeat-spokes-2'),
        q('stencil-repeat-spokes-3'),
      ],
      notches: [
        q('stencil-repeat-notch-0'),
        q('stencil-repeat-notch-1'),
        q('stencil-repeat-notch-2'),
        q('stencil-repeat-notch-3'),
        q('stencil-repeat-notch-4'),
      ],
      prints: [
        { el: q('stencil-repeat-print-0'), x: 1624, y: 458, freq: 1.15, phase: 0.2, amp: 2.6 },
        { el: q('stencil-repeat-print-1'), x: 1693, y: 458, freq: 1.38, phase: 1.9, amp: 2.2 },
        { el: q('stencil-repeat-print-2'), x: 1762, y: 458, freq: 1.04, phase: 3.7, amp: 2.9 },
        { el: q('stencil-repeat-print-3'), x: 1624, y: 548, freq: 1.46, phase: 0.9, amp: 2.4 },
        { el: q('stencil-repeat-print-4'), x: 1693, y: 548, freq: 1.18, phase: 2.8, amp: 2.7 },
        { el: q('stencil-repeat-print-5'), x: 1762, y: 548, freq: 1.62, phase: 4.4, amp: 2.0 },
      ],
      ripples: [
        { el: q('stencil-repeat-ripple-1a'), period: 3.4, offset: 0.0, maxRx: 25, maxRy: 6.2 },
        { el: q('stencil-repeat-ripple-1b'), period: 3.4, offset: 1.7, maxRx: 25, maxRy: 6.2 },
        { el: q('stencil-repeat-ripple-2a'), period: 4.6, offset: 0.4, maxRx: 30, maxRy: 7.0 },
        { el: q('stencil-repeat-ripple-2b'), period: 4.6, offset: 2.7, maxRx: 30, maxRy: 7.0 },
      ],
    };

    this.SPACING = 104;
    this.WHEEL_R = 14;
    this.HANDLE_X0 = 768;
    this.HANDLE_Y = 694;
    this.SHOULDER_X = 1050;
    this.SHOULDER_Y = 1140;
    this.currentStep = 1;
    this.notchState = [-1, -1, -1, -1, -1];
  },

  easeInOutCubic(u) {
    const x = u < 0 ? 0 : u > 1 ? 1 : u;
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  },

  settleOffset(sinceLand) {
    if (sinceLand < 0 || sinceLand > 0.65) return 0;
    return 0.022 * Math.sin(sinceLand * 22) * Math.exp(-sinceLand * 8.5);
  },

  computeState(step, tau) {
    const s = this.easeInOutCubic;
    const settle = this.settleOffset;

    if (step <= 0) {
      return { d: 0, maxReached: 0 };
    }

    if (step === 1) {
      // Hold at 0 -> slide to 1 (mismatch) -> hold -> slide to 2 (first repeat) -> hold
      if (tau < 0.70) {
        return { d: 0, maxReached: 0 };
      }
      if (tau < 2.00) {
        const u = (tau - 0.70) / 1.30;
        return { d: s(u), maxReached: 0 };
      }
      if (tau < 3.40) {
        return { d: 1 + settle(tau - 2.00), maxReached: 1 };
      }
      if (tau < 4.70) {
        const u = (tau - 3.40) / 1.30;
        return { d: 1 + s(u), maxReached: 1 };
      }
      return { d: 2 + settle(tau - 4.70), maxReached: 2 };
    }

    // Step 2: starts seamlessly at d = 2 -> 3 (mismatch) -> 4 (second repeat) -> smooth return cycle forever
    if (tau < 0.65) {
      return { d: 2, maxReached: 2 };
    }
    if (tau < 1.95) {
      const u = (tau - 0.65) / 1.30;
      return { d: 2 + s(u), maxReached: 2 };
    }
    if (tau < 3.35) {
      return { d: 3 + settle(tau - 1.95), maxReached: 3 };
    }
    if (tau < 4.65) {
      const u = (tau - 3.35) / 1.30;
      return { d: 3 + s(u), maxReached: 3 };
    }
    if (tau < 8.15) {
      return { d: 4 + settle(tau - 4.65), maxReached: 4 };
    }

    // Continuous looping cycle after the first landing at 4 (period 16.40 s)
    const c = (tau - 8.15) % 16.40;
    if (c < 1.80) {
      const u = c / 1.80;
      return { d: 4 - 4 * s(u), maxReached: 4 };
    }
    if (c < 2.80) {
      return { d: 0 + settle(c - 1.80), maxReached: 4 };
    }
    if (c < 4.00) {
      return { d: s((c - 2.80) / 1.20), maxReached: 4 };
    }
    if (c < 5.20) {
      return { d: 1 + settle(c - 4.00), maxReached: 4 };
    }
    if (c < 6.40) {
      return { d: 1 + s((c - 5.20) / 1.20), maxReached: 4 };
    }
    if (c < 7.80) {
      return { d: 2 + settle(c - 6.40), maxReached: 4 };
    }
    if (c < 9.00) {
      return { d: 2 + s((c - 7.80) / 1.20), maxReached: 4 };
    }
    if (c < 10.20) {
      return { d: 3 + settle(c - 9.00), maxReached: 4 };
    }
    if (c < 11.40) {
      return { d: 3 + s((c - 10.20) / 1.20), maxReached: 4 };
    }
    return { d: 4 + settle(c - 11.40), maxReached: 4 };
  },

  step(n, api) {
    this.currentStep = n;
    // Reset notch cache so jumps immediately repaint accurate states
    this.notchState = [-1, -1, -1, -1, -1];
  },

  draw(api, t, dt) {
    const refs = this.refs;
    if (!refs || !refs.carriage) return;

    const stepStart = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const tau = Math.max(0, t - stepStart);
    const state = this.computeState(this.currentStep, tau);

    const d = Math.max(0, Math.min(4.05, state.d));
    const dx = d * this.SPACING;
    const clampedDx = Math.max(0, Math.min(4 * this.SPACING, dx));

    // 1. Main carriage translation
    refs.carriage.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');

    // 2. Four steel wheels rolling without slip (angle = arc / r)
    const wheelDeg = (dx / this.WHEEL_R) * (180 / Math.PI);
    const wheelAttr = 'rotate(' + wheelDeg.toFixed(2) + ')';
    for (let i = 0; i < refs.spokes.length; i++) {
      if (refs.spokes[i]) {
        refs.spokes[i].setAttribute('transform', wheelAttr);
      }
    }

    // 3. Alignment glow-free amber lighting at even spacings (0, 2, 4)
    const evenDist = Math.min(
      Math.abs(d - 0),
      Math.abs(d - 2),
      Math.abs(d - 4)
    );
    const rawMatch = Math.max(0, 1 - evenDist / 0.16);
    const matchStrength = rawMatch * rawMatch * (3 - 2 * rawMatch);
    const pulse = 0.78 + 0.22 * Math.sin(t * 3.6);

    if (refs.amberOutlines) {
      refs.amberOutlines.setAttribute('opacity', matchStrength.toFixed(3));
    }
    if (refs.matchHalos) {
      refs.matchHalos.setAttribute('opacity', (matchStrength * (0.72 + 0.28 * pulse)).toFixed(3));
    }
    if (refs.matchTicks) {
      refs.matchTicks.setAttribute('opacity', (matchStrength * pulse).toFixed(3));
    }

    // 4. Spacing gauge fill bar and notch indicators
    const barW = clampedDx.toFixed(2);
    if (refs.gaugeFill) {
      refs.gaugeFill.setAttribute('width', barW);
    }
    if (refs.gaugeFillAmber) {
      refs.gaugeFillAmber.setAttribute('width', barW);
      refs.gaugeFillAmber.setAttribute('opacity', matchStrength.toFixed(3));
    }

    const nearest = Math.round(d);
    const onStop = Math.abs(d - nearest) < 0.08;
    for (let k = 0; k < 5; k++) {
      const notchEl = refs.notches[k];
      if (!notchEl) continue;
      const isEven = (k % 2) === 0;
      const isActive = onStop && nearest === k;
      const isPassed = k <= state.maxReached;
      // Encode visual state cleanly (0 = empty, 1 = passed odd, 2 = passed even, 3 = active odd, 4 = active even)
      let code = 0;
      if (isActive) {
        code = isEven ? 4 : 3;
      } else if (isPassed) {
        code = isEven ? 2 : 1;
      }
      if (this.notchState[k] !== code) {
        this.notchState[k] = code;
        if (code === 0) {
          notchEl.setAttribute('fill', 'var(--sk-pale-strong)');
          notchEl.setAttribute('stroke', 'var(--sk-navy)');
        } else if (code === 1) {
          notchEl.setAttribute('fill', 'var(--sk-pale-border)');
          notchEl.setAttribute('stroke', 'var(--sk-blue-line)');
        } else if (code === 2) {
          notchEl.setAttribute('fill', 'var(--sk-accent-soft)');
          notchEl.setAttribute('stroke', 'var(--sk-accent)');
        } else if (code === 3) {
          notchEl.setAttribute('fill', 'var(--sk-blue-mid)');
          notchEl.setAttribute('stroke', 'var(--sk-navy)');
        } else {
          notchEl.setAttribute('fill', 'var(--sk-accent)');
          notchEl.setAttribute('stroke', 'var(--sk-navy)');
        }
      }
    }

    // 5. Coupled operator hand & forearm pivoting cleanly to off-screen shoulder
    const handleX = this.HANDLE_X0 + dx;
    const breatheY = Math.sin(t * 1.55) * 1.3;
    const armDeg = Math.atan2(handleX - this.SHOULDER_X, this.SHOULDER_Y - this.HANDLE_Y) * (180 / Math.PI);
    if (refs.handRig) {
      refs.handRig.setAttribute('transform', 'translate(' + handleX.toFixed(2) + ' ' + (this.HANDLE_Y + breatheY).toFixed(2) + ')');
    }
    if (refs.forearm) {
      refs.forearm.setAttribute('transform', 'rotate(' + armDeg.toFixed(2) + ')');
    }
    if (refs.hand) {
      const wristTilt = armDeg * 0.22;
      refs.hand.setAttribute('transform', 'rotate(' + wristTilt.toFixed(2) + ')');
    }

    // 6. Quiet ambient motion: 6 hanging prints swaying independently on drying rack
    for (let p = 0; p < refs.prints.length; p++) {
      const pr = refs.prints[p];
      if (!pr.el) continue;
      const sway = Math.sin(t * pr.freq + pr.phase) * pr.amp;
      pr.el.setAttribute('transform', 'translate(' + pr.x + ' ' + pr.y + ') rotate(' + sway.toFixed(2) + ')');
    }

    // 7. Quiet ambient motion: staggered expanding ink surface ripples in both pots
    for (let r = 0; r < refs.ripples.length; r++) {
      const rp = refs.ripples[r];
      if (!rp.el) continue;
      const u = ((t + rp.offset) % rp.period) / rp.period;
      const rx = 4 + u * (rp.maxRx - 4);
      const ry = 1.2 + u * (rp.maxRy - 1.2);
      const op = (1 - u) * (1 - u) * 0.72;
      rp.el.setAttribute('rx', rx.toFixed(2));
      rp.el.setAttribute('ry', ry.toFixed(2));
      rp.el.setAttribute('opacity', op.toFixed(3));
    }
  },

  dispose() {
    this.refs = null;
    this.notchState = [-1, -1, -1, -1, -1];
  },
});
