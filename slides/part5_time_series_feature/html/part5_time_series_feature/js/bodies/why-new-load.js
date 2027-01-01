Scene.register('why-new-load', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#' + id);

    this.els = {
      bearingRotor: q('why-new-load-bearing-rotor'),
      brakeRotor: q('why-new-load-brake-disc-rotor'),
      shaftLeftMarks: q('why-new-load-shaft-left-marks'),
      shaftMidMarks: q('why-new-load-shaft-mid-marks'),
      shaftRightMarks: q('why-new-load-shaft-right-marks'),
      couplingBolts: [
        q('why-new-load-coupling-bolt-0'),
        q('why-new-load-coupling-bolt-1'),
        q('why-new-load-coupling-bolt-2'),
        q('why-new-load-coupling-bolt-3'),
      ],
      airLines: [
        q('why-new-load-air-1'),
        q('why-new-load-air-2'),
        q('why-new-load-air-3'),
      ],
      leverAssembly: q('why-new-load-lever-assembly'),
      weight1: q('why-new-load-weight-1'),
      caliperIndicator: q('why-new-load-caliper-indicator'),
      weight2Group: q('why-new-load-weight-2-group'),
      hoistChain: q('why-new-load-hoist-chain'),
      weight2Mover: q('why-new-load-weight-2-mover'),
      signOriginal: q('why-new-load-sign-original'),
      signChanged: q('why-new-load-sign-changed'),
    };

    // Constant clockwise angular speed (deg/s) across all steps
    this.omegaDeg = 42;
    this.currentStep = 1;
    this.lastStepStarted = 0;

    // Ensure step 2 elements start completely hidden
    this._setStep2Visibility(false);
  },

  step(n, api) {
    this.currentStep = n;
    this.lastStepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    this._setStep2Visibility(n >= 2);
  },

  _setStep2Visibility(visible) {
    const { weight2Group, signChanged, caliperIndicator } = this.els;
    if (weight2Group) {
      weight2Group.setAttribute('visibility', visible ? 'visible' : 'hidden');
      if (!visible) weight2Group.setAttribute('opacity', '0');
    }
    if (signChanged) {
      signChanged.setAttribute('visibility', visible ? 'visible' : 'hidden');
      if (!visible) signChanged.setAttribute('opacity', '0');
    }
    if (caliperIndicator && !visible) {
      caliperIndicator.setAttribute('fill', 'var(--sk-pale)');
    }
  },

  _clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  },

  _easeInOutCubic(x) {
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  },

  _easeOutCubic(x) {
    return 1 - Math.pow(1 - x, 3);
  },

  draw(api, t) {
    const els = this.els;
    if (!els) return;

    const step = this.currentStep;
    const stepStarted = (api && typeof api.stepStarted === 'number')
      ? api.stepStarted
      : this.lastStepStarted;
    const u = Math.max(0, t - stepStarted);

    // ------------------------------------------------------------
    // 1. Constant-speed clockwise rotation (motor, coupling,
    //    torque shaft, open ball bearing, and big brake disc)
    // ------------------------------------------------------------
    const angle = (t * this.omegaDeg) % 360;
    const rad = angle * (Math.PI / 180);

    if (els.bearingRotor) {
      els.bearingRotor.setAttribute('transform', 'rotate(' + angle.toFixed(2) + ' 990 648)');
    }

    if (els.brakeRotor) {
      els.brakeRotor.setAttribute('transform', 'rotate(' + angle.toFixed(2) + ' 1335 648)');
    }

    // Coupling bolts revolving around the horizontal shaft centerline (y = 648)
    // Downward motion on the front face matches clockwise rotation
    const flangeRadius = 38;
    for (let i = 0; i < els.couplingBolts.length; i++) {
      const bolt = els.couplingBolts[i];
      if (!bolt) continue;
      const theta = rad + i * (Math.PI / 2);
      const dy = flangeRadius * Math.sin(theta);
      const frontFactor = Math.cos(theta);
      // Show bolts cleanly on the front pass, tuck away on the back pass
      const opacity = frontFactor >= -0.15
        ? this._clamp((frontFactor + 0.15) / 0.35, 0, 1)
        : 0;
      bolt.setAttribute('transform', 'translate(0 ' + dy.toFixed(2) + ')');
      bolt.setAttribute('opacity', opacity.toFixed(3));
    }

    // Helical shaft rotation stripes gliding smoothly downward in sync
    const shaftCycle = ((t * this.omegaDeg) / 90) % 1;
    const shaftDy = (shaftCycle - 0.5) * 24;
    const shaftTransform = 'translate(0 ' + shaftDy.toFixed(2) + ')';
    if (els.shaftLeftMarks) els.shaftLeftMarks.setAttribute('transform', shaftTransform);
    if (els.shaftMidMarks) els.shaftMidMarks.setAttribute('transform', shaftTransform);
    if (els.shaftRightMarks) els.shaftRightMarks.setAttribute('transform', shaftTransform);

    // ------------------------------------------------------------
    // 2. Quiet ambient motions: cooling air intake & sign sway
    // ------------------------------------------------------------
    for (let i = 0; i < els.airLines.length; i++) {
      const line = els.airLines[i];
      if (!line) continue;
      const phase = ((t * 0.42) + i * 0.33) % 1;
      const dx = (phase - 0.5) * 22;
      const alpha = Math.sin(phase * Math.PI) * 0.72;
      line.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');
      line.setAttribute('opacity', alpha.toFixed(3));
    }

    // Gentle natural air-draft sway for 'Original condition' sign
    const origSway = 0.45 * Math.sin(t * 1.15);
    if (els.signOriginal) {
      els.signOriginal.setAttribute('transform', 'rotate(' + origSway.toFixed(3) + ' 1304 436)');
    }

    // ------------------------------------------------------------
    // 3. Step 2 transition: second weight lowered by hook onto
    //    lever arm and 'Changed load' sign enters; speed stays constant
    // ------------------------------------------------------------
    let leverDeg = 0;
    let weight1Swing = 0.25 * Math.sin(t * 1.9);

    if (step >= 2) {
      // Sign 2 ('Changed load') fades in and settles with a gentle pendulum swing
      if (els.signChanged) {
        const signFade = this._clamp(u / 0.35, 0, 1);
        const signDropP = this._easeOutCubic(this._clamp(u / 0.85, 0, 1));
        const signDy = (1 - signDropP) * -20;
        const signDamp = Math.exp(-1.7 * u) * Math.sin(4.8 * u) * 2.4;
        const signQuiet = 0.4 * Math.sin(t * 1.38 + 0.8);
        const signAngle = signDamp + signQuiet;

        els.signChanged.setAttribute('visibility', 'visible');
        els.signChanged.setAttribute('opacity', signFade.toFixed(3));
        els.signChanged.setAttribute(
          'transform',
          'translate(0 ' + signDy.toFixed(2) + ') rotate(' + signAngle.toFixed(3) + ' 1668 436)'
        );
      }

      // Weight 2 lowered from overhead hoist onto lever notch at x=1715
      const dropDuration = 1.65;
      const dropP = this._easeInOutCubic(this._clamp(u / dropDuration, 0, 1));
      const weightFade = this._clamp(u / 0.28, 0, 1);
      const startOffsetY = -148;
      let weight2Dy = startOffsetY * (1 - dropP);

      // Subtle damped settle once Weight 2 seats on the lever arm
      let weight2Swing = 0;
      if (u >= dropDuration) {
        const s = u - dropDuration;
        const settle = Math.exp(-3.4 * s) * Math.sin(9.5 * s);
        weight2Dy = settle * 2.2;
        weight2Swing = settle * 1.6 + 0.22 * Math.sin(t * 2.05 + 0.5);
      } else {
        weight2Swing = Math.sin(u * 4.2) * 1.4 * (1 - dropP);
      }

      // Lever arm reacts gently as Weight 2 transfers load onto it
      const seatStart = 1.45;
      if (u > seatStart) {
        const ls = u - seatStart;
        const dampCos = Math.exp(-3.2 * ls) * Math.cos(8.5 * ls);
        leverDeg = 1.35 * (1 - dampCos);
        weight1Swing += Math.exp(-2.8 * ls) * Math.sin(7.5 * ls) * 1.8;
      }

      // Compute lever vertical displacement at x=1715 so seated weight tracks lever
      const leverRad = leverDeg * (Math.PI / 180);
      const seatLeverDy = Math.sin(leverRad) * (1715 - 1335);
      const totalWeight2Y = weight2Dy + (u >= seatStart ? seatLeverDy : 0);

      if (els.weight2Group) {
        els.weight2Group.setAttribute('visibility', 'visible');
        els.weight2Group.setAttribute('opacity', weightFade.toFixed(3));
      }

      if (els.hoistChain) {
        const chainEndY = 656 + totalWeight2Y;
        els.hoistChain.setAttribute('y2', chainEndY.toFixed(1));
      }

      if (els.weight2Mover) {
        els.weight2Mover.setAttribute(
          'transform',
          'translate(0 ' + totalWeight2Y.toFixed(2) + ') rotate(' + weight2Swing.toFixed(3) + ' 1715 660)'
        );
      }

      if (els.caliperIndicator) {
        els.caliperIndicator.setAttribute(
          'fill',
          u >= seatStart ? 'var(--sk-accent)' : 'var(--sk-pale)'
        );
      }
    }

    // Apply lever arm angle and keep Weight 1 hanging vertically with subtle sway
    if (els.leverAssembly) {
      els.leverAssembly.setAttribute('transform', 'rotate(' + leverDeg.toFixed(3) + ' 1335 648)');
    }
    if (els.weight1) {
      const counterRot = -leverDeg + weight1Swing;
      els.weight1.setAttribute('transform', 'rotate(' + counterRot.toFixed(3) + ' 1595 660)');
    }
  },

  dispose() {
    this.els = null;
  },
});
