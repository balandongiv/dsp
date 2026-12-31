Scene.register('why-clipping', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#why-clipping-' + id);

    this.stepNum = 1;
    this.el = {
      slabGroup: q('slab-group'),
      bbPendulum: q('bb-pendulum'),
      bbSpring: q('bb-spring'),
      stopHitL: q('stop-hit-l'),
      stopHitR: q('stop-hit-r'),
      smMass: q('sm-mass'),
      smFlexTop: q('sm-flex-top'),
      smFlexBot: q('sm-flex-bot'),
      cableBB: q('cable-bb'),
      cableSM: q('cable-sm'),
      paperSM: q('paper-sm'),
      clipBandTop: q('clip-band-top'),
      clipBandBot: q('clip-band-bot'),
      antenna: q('antenna'),
      signalArc1: q('signal-arc-1'),
      signalArc2: q('signal-arc-2'),
      ledLeft: q('led-left'),
      ledRight: q('led-right'),
      grass: [],
    };

    for (let i = 1; i <= 8; i++) {
      const g = q('grass-' + i);
      if (g) {
        this.el.grass.push({
          node: g,
          baseX: [46, 342, 520, 760, 1060, 1340, 1640, 1856][i - 1],
          phase: i * 0.93,
          freq: 0.85 + (i % 3) * 0.14,
          amp: 2.2 + (i % 2) * 1.1,
        });
      }
    }

    // Motion parameters (steady, calm display pace)
    this.omega = (2 * Math.PI) / 4.2; // 4.2 s oscillation period
    this.slabAmp = 16;                // +/- 16 px sideways slab travel
    this.bbLag = 0.58;                // soft pendulum phase lag (rad)
    this.bbFreeAmp = 24.5;            // unconstrained lag amplitude
    this.bbStopLimit = 15.0;          // physical stop contact clearance (px)
    this.smLag = 0.12;                // stiff accelerometer tiny phase lag
    this.smAmp = 1.8;                 // tiny relative deflection (px)
  },

  step(n, api) {
    this.stepNum = n;
    // Ensure immediate state consistency even when jumping or stepping back
    if (this.el && this.el.paperSM) {
      if (n < 2) {
        this.el.paperSM.setAttribute('visibility', 'hidden');
        this.el.paperSM.setAttribute('opacity', '0');
      } else {
        this.el.paperSM.setAttribute('visibility', 'visible');
        if (n >= 3) {
          this.el.paperSM.setAttribute('opacity', '1');
        }
      }
    }
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.slabGroup) return;

    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const smoothstep = (e0, e1, x) => {
      const u = clamp((x - e0) / (e1 - e0), 0, 1);
      return u * u * (3 - 2 * u);
    };

    // 1. Main movement: gentle, even sideways ground-motion oscillation of the shared slab
    const phase = this.omega * t;
    const slabX = this.slabAmp * Math.sin(phase);
    el.slabGroup.setAttribute('transform', 'translate(' + slabX.toFixed(2) + ' 0)');

    // 2. Consequence A: Broadband soft pendulum lags behind slab & hits its left/right stop
    const bbRaw = -this.bbFreeAmp * Math.sin(phase - this.bbLag);
    const bbRel = clamp(bbRaw, -this.bbStopLimit, this.bbStopLimit);
    // Subtle vertical arc lift as the leaf spring swings
    const bbLift = -(bbRel * bbRel) * 0.008;

    if (el.bbPendulum) {
      el.bbPendulum.setAttribute(
        'transform',
        'translate(' + bbRel.toFixed(2) + ' ' + bbLift.toFixed(2) + ')'
      );
    }

    // Flex the broadband leaf spring smoothly between top clamp (640, 606) and mass top (640 + bbRel, 636 + bbLift)
    if (el.bbSpring) {
      const topX = 640;
      const topY = 606;
      const endX = 640 + bbRel;
      const endY = 636 + bbLift;
      const ctrlX = 640 + bbRel * 0.28;
      const ctrlY = 621;
      el.bbSpring.setAttribute(
        'd',
        'M ' + topX + ' ' + topY +
        ' Q ' + ctrlX.toFixed(2) + ' ' + ctrlY +
        ' ' + endX.toFixed(2) + ' ' + endY.toFixed(2)
      );
    }

    // Stop contact intensity (0 when clear, 1 when pressed firmly against stop)
    const hitLeft = smoothstep(this.bbStopLimit - 1.2, this.bbStopLimit + 1.5, -bbRaw);
    const hitRight = smoothstep(this.bbStopLimit - 1.2, this.bbStopLimit + 1.5, bbRaw);

    if (el.stopHitL) {
      el.stopHitL.setAttribute('opacity', hitLeft.toFixed(3));
    }
    if (el.stopHitR) {
      el.stopHitR.setAttribute('opacity', hitRight.toFixed(3));
    }

    // Sync subtle highlight pulse on the left paper's flat-cut top/bottom bands with stop contact
    if (el.clipBandTop) {
      const topAlpha = 0.52 + 0.42 * hitRight;
      el.clipBandTop.setAttribute('opacity', topAlpha.toFixed(3));
    }
    if (el.clipBandBot) {
      const botAlpha = 0.52 + 0.42 * hitLeft;
      el.clipBandBot.setAttribute('opacity', botAlpha.toFixed(3));
    }

    // 3. Consequence B: Strong-motion stiff mass barely moves inside its sturdy case
    const smRel = -this.smAmp * Math.sin(phase - this.smLag);
    if (el.smMass) {
      el.smMass.setAttribute('transform', 'translate(' + smRel.toFixed(2) + ' 0)');
    }
    if (el.smFlexTop) {
      const mx = (1560 + smRel).toFixed(2);
      el.smFlexTop.setAttribute('d', 'M 1560 614 Q 1560 624 ' + mx + ' 634');
    }
    if (el.smFlexBot) {
      const mx = (1560 + smRel).toFixed(2);
      el.smFlexBot.setAttribute('d', 'M ' + mx + ' 670 Q 1560 678 1560 686');
    }

    // 4. Flexible signal cables flexing smoothly between fixed vault wall boxes and moving sensors
    if (el.cableBB) {
      const bbPlugX = 556 + slabX;
      const midSagY = 594 + slabX * 0.22;
      el.cableBB.setAttribute(
        'd',
        'M 458 534 C 486 534 ' +
        (502 + slabX * 0.45).toFixed(1) + ' ' + midSagY.toFixed(1) + ' ' +
        bbPlugX.toFixed(1) + ' 565'
      );
    }
    if (el.cableSM) {
      const smPlugX = 1636 + slabX;
      const midSagY = 594 - slabX * 0.22;
      el.cableSM.setAttribute(
        'd',
        'M 1742 534 C 1714 534 ' +
        (1698 + slabX * 0.45).toFixed(1) + ' ' + midSagY.toFixed(1) + ' ' +
        smPlugX.toFixed(1) + ' 565'
      );
    }

    // 5. Step-dependent visibility for the right paper (Step 2+)
    if (el.paperSM) {
      if (this.stepNum < 2) {
        el.paperSM.setAttribute('visibility', 'hidden');
        el.paperSM.setAttribute('opacity', '0');
      } else if (this.stepNum === 2) {
        const elapsed = Math.max(0, t - (api.stepStarted || 0));
        const alpha = smoothstep(0, 0.45, elapsed);
        el.paperSM.setAttribute('visibility', 'visible');
        el.paperSM.setAttribute('opacity', alpha.toFixed(3));
      } else {
        el.paperSM.setAttribute('visibility', 'visible');
        el.paperSM.setAttribute('opacity', '1');
      }
    }

    // 6. Quiet ambient natural movements (own independent rhythms)
    // Grass tufts swaying gently in a slow breeze
    for (let i = 0; i < el.grass.length; i++) {
      const item = el.grass[i];
      const sway = item.amp * Math.sin(t * item.freq + item.phase);
      item.node.setAttribute(
        'transform',
        'translate(' + item.baseX + ' 428) skewX(' + sway.toFixed(2) + ')'
      );
    }

    // Gentle antenna breeze sway & quiet telemetry pulse
    if (el.antenna) {
      const antSway = 0.7 * Math.sin(t * 0.95 + 0.4);
      el.antenna.setAttribute(
        'transform',
        'translate(136 332) rotate(' + antSway.toFixed(2) + ')'
      );
    }
    const sigPhase = (t * 0.55) % 1;
    if (el.signalArc1) {
      const a1 = 0.2 + 0.55 * Math.sin(sigPhase * Math.PI);
      el.signalArc1.setAttribute('opacity', a1.toFixed(2));
    }
    if (el.signalArc2) {
      const p2 = (sigPhase + 0.75) % 1;
      const a2 = 0.12 + 0.45 * Math.sin(p2 * Math.PI);
      el.signalArc2.setAttribute('opacity', a2.toFixed(2));
    }

    // Calm status LED heartbeat on the vault junction boxes
    const ledPulse = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.05));
    if (el.ledLeft) {
      el.ledLeft.setAttribute('opacity', ledPulse.toFixed(2));
    }
    if (el.ledRight) {
      el.ledRight.setAttribute('opacity', ledPulse.toFixed(2));
    }
  },

  dispose() {
    this.el = null;
  },
});
