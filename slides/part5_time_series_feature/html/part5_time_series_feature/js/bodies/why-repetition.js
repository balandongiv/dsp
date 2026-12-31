Scene.register('why-repetition', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const q = (id) => api.slide.querySelector('#' + id);

    // Core kinematic and visual constants
    this.STEP_PERIOD = 0.90;           // seconds per step
    this.STRIDE_PERIOD = 1.80;         // seconds per full stride (2 steps)
    this.CORRIDOR_SPEED = 210;         // px/s (exact stance-foot ground speed)
    this.STEP_PX = this.CORRIDOR_SPEED * this.STEP_PERIOD; // 189 px per step
    this.TILE_W = 1920;
    this.WALKER_X = 1040;
    this.HIP_BASE_Y = 588;
    this.ANKLE_GROUND_Y = 820;
    this.THIGH_LEN = 126;
    this.SHIN_LEN = 122;
    this.STRIP_RIGHT_X = 992;
    this.STRIP_CENTER_Y = 575;

    this.currentStep = 1;
    this.stepTimes = { 1: 0, 2: null, 3: null };

    // Cache DOM elements
    this.els = {
      tileA: q('why-repetition-tile-a'),
      tileB: q('why-repetition-tile-b'),
      floorMarksA: q('why-repetition-floor-marks-a'),
      floorMarksB: q('why-repetition-floor-marks-b'),
      visitor: q('why-repetition-visitor'),
      stripGroup: q('why-repetition-strip-group'),
      stripClipRect: q('why-repetition-strip-clip-rect'),
      traceClipRect: q('why-repetition-trace-clip-rect'),
      stripPerfs: q('why-repetition-strip-perfs'),
      tracePath: q('why-repetition-trace-path'),
      spanHighlight: q('why-repetition-span-highlight'),
      sweepLine: q('why-repetition-sweep-line'),
      sweepDot: q('why-repetition-sweep-dot'),
      peakDot1: q('why-repetition-peak-dot-1'),
      peakDot2: q('why-repetition-peak-dot-2'),
      stylus: q('why-repetition-stylus'),
      stylusDot: q('why-repetition-stylus-dot'),
      bracketGroup: q('why-repetition-bracket-group'),
      guide1: q('why-repetition-guide-1'),
      guide2: q('why-repetition-guide-2'),
      bracketPath: q('why-repetition-bracket-path'),
      bracketAccent: q('why-repetition-bracket-accent'),
      bracketTick: q('why-repetition-bracket-tick'),
      stepLabelGroup: q('why-repetition-step-label-group'),
      walkerShadow: q('why-repetition-walker-shadow'),
      upperBody: q('why-repetition-upper-body'),
      head: q('why-repetition-head'),
      sensorLed: q('why-repetition-sensor-led'),
      sensorLeader: q('why-repetition-sensor-leader'),
      sensorLeaderDot: q('why-repetition-sensor-leader-dot'),
      farThigh: q('why-repetition-far-thigh'),
      farShin: q('why-repetition-far-shin'),
      farShoe: q('why-repetition-far-shoe'),
      nearThigh: q('why-repetition-near-thigh'),
      nearShin: q('why-repetition-near-shin'),
      nearShoe: q('why-repetition-near-shoe'),
      farUpperArm: q('why-repetition-far-upper-arm'),
      farForearm: q('why-repetition-far-forearm'),
      nearUpperArm: q('why-repetition-near-upper-arm'),
      nearForearm: q('why-repetition-near-forearm'),
    };

    // Build repeating clinic corridor floor marks on both tiles
    const buildFloorMarks = (parent) => {
      if (!parent) return;
      parent.textContent = '';
      const spacing = 192; // 10 evenly spaced marks per 1920px tile
      for (let x = 48; x < this.TILE_W; x += spacing) {
        const seam = document.createElementNS(svgNS, 'line');
        seam.setAttribute('x1', String(x));
        seam.setAttribute('y1', '782');
        seam.setAttribute('x2', String(x));
        seam.setAttribute('y2', '864');
        seam.setAttribute('stroke', 'var(--sk-pale-strong)');
        seam.setAttribute('stroke-width', '2.5');
        parent.appendChild(seam);

        const tick = document.createElementNS(svgNS, 'line');
        tick.setAttribute('x1', String(x));
        tick.setAttribute('y1', '828');
        tick.setAttribute('x2', String(x));
        tick.setAttribute('y2', '848');
        tick.setAttribute('stroke', 'var(--sk-blue-line)');
        tick.setAttribute('stroke-width', '3');
        tick.setAttribute('stroke-linecap', 'round');
        parent.appendChild(tick);

        const diamond = document.createElementNS(svgNS, 'polygon');
        diamond.setAttribute(
          'points',
          `${x},832 ${x + 6},838 ${x},844 ${x - 6},838`
        );
        diamond.setAttribute('fill', 'var(--sk-card)');
        diamond.setAttribute('stroke', 'var(--sk-blue-line)');
        diamond.setAttribute('stroke-width', '2');
        parent.appendChild(diamond);
      }
    };
    buildFloorMarks(this.els.floorMarksA);
    buildFloorMarks(this.els.floorMarksB);

    // Build scrolling tractor-feed perforations on the paper strip
    if (this.els.stripPerfs) {
      this.els.stripPerfs.textContent = '';
      this.PERF_SPACING = 36;
      for (let x = -36; x <= 1044; x += this.PERF_SPACING) {
        const topDot = document.createElementNS(svgNS, 'circle');
        topDot.setAttribute('cx', String(x));
        topDot.setAttribute('cy', '534');
        topDot.setAttribute('r', '2.3');
        topDot.setAttribute('fill', 'var(--sk-pale-border)');
        this.els.stripPerfs.appendChild(topDot);

        const botDot = document.createElementNS(svgNS, 'circle');
        botDot.setAttribute('cx', String(x));
        botDot.setAttribute('cy', '616');
        botDot.setAttribute('r', '2.3');
        botDot.setAttribute('fill', 'var(--sk-pale-border)');
        this.els.stripPerfs.appendChild(botDot);
      }
    }

    // Cache foliage groups inside the tiles for quiet air-current sway
    this.foliageEls = Array.from(
      api.slide.querySelectorAll('.why-repetition-plant-foliage')
    );
  },

  step(n, api) {
    this.currentStep = n;
    const now = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    this.stepTimes[n] = now;
    if (n < 2) {
      this.stepTimes[2] = null;
      this.stepTimes[3] = null;
    } else if (n < 3) {
      this.stepTimes[3] = null;
    } else if (this.stepTimes[2] === null) {
      // Jumped straight to step 3
      this.stepTimes[2] = now - 2;
    }
  },

  // Smoothstep helper
  smoothstep(edge0, edge1, x) {
    const u = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return u * u * (3 - 2 * u);
  },

  // Unscaled waist vertical acceleration trace as a function of continuous step count s
  // Peak occurs at integer s (in phase with each footfall); alternating even/odd step amplitude
  traceValue(s) {
    // Distance to nearest integer step
    const k = Math.round(s);
    const d = s - k;
    const isEven = (k % 2 === 0);
    // Primary step bump (Gaussian-like bell) + subtle natural dip & secondary harmonic
    const amp = isEven ? 31 : 25.5;
    const mainBump = amp * Math.exp(-(d * d) / 0.032);
    const preDip = -7.5 * Math.exp(-((d + 0.24) * (d + 0.24)) / 0.025);
    const postDip = -9.0 * Math.exp(-((d - 0.25) * (d - 0.25)) / 0.028);
    const gentleWave = 3.2 * Math.cos(2 * Math.PI * s);
    return mainBump + preDip + postDip + gentleWave;
  },

  // 2-link Inverse Kinematics for a human leg (knee bends forward, +X)
  solveLegIK(hipX, hipY, ankleX, ankleY) {
    const L1 = this.THIGH_LEN;
    const L2 = this.SHIN_LEN;
    const dx = ankleX - hipX;
    const dy = ankleY - hipY;
    let dist = Math.hypot(dx, dy);
    const maxDist = L1 + L2 - 2;
    const minDist = Math.abs(L1 - L2) + 4;
    if (dist > maxDist) dist = maxDist;
    if (dist < minDist) dist = minDist;

    const baseAngle = Math.atan2(dx, dy); // angle from +Y downward, + is forward (+X)
    const cosA = (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist);
    const alpha = Math.acos(Math.max(-1, Math.min(1, cosA)));
    // Knee bends forward (+X), so thigh swings slightly more forward than baseAngle
    const thighAngle = baseAngle + alpha;
    const kneeX = hipX + L1 * Math.sin(thighAngle);
    const kneeY = hipY + L1 * Math.cos(thighAngle);
    const shinAngle = Math.atan2(ankleX - kneeX, ankleY - kneeY);

    return {
      kneeX,
      kneeY,
      thighDeg: (-thighAngle * 180) / Math.PI,
      shinDeg: (-shinAngle * 180) / Math.PI,
    };
  },

  // Compute ankle trajectory for normalized stride phase u in [0, 1)
  // Stance phase u in [0, 0.55]: foot planted on ground, glides backward at exact corridor speed
  // Swing phase u in [0.55, 1.0]: foot lifts smoothly and swings forward
  legPose(u, hipX, hipY) {
    const stanceFrac = 0.55;
    const halfStride = (this.CORRIDOR_SPEED * this.STRIDE_PERIOD * stanceFrac) / 2; // ~103.95 px
    let ankleX, ankleY, footTiltDeg;

    if (u < stanceFrac) {
      const p = u / stanceFrac; // 0 -> 1
      ankleX = hipX + halfStride * (1 - 2 * p);
      ankleY = this.ANKLE_GROUND_Y;
      // Subtle heel-strike settle at start, slight heel-lift at push-off
      if (p < 0.12) {
        footTiltDeg = -14 * (1 - p / 0.12);
      } else if (p > 0.84) {
        const push = (p - 0.84) / 0.16;
        footTiltDeg = 18 * push;
        ankleY -= 6 * push;
      } else {
        footTiltDeg = 0;
      }
    } else {
      const q = (u - stanceFrac) / (1 - stanceFrac); // 0 -> 1
      const ease = q * q * (3 - 2 * q);
      ankleX = hipX + halfStride * (-1 + 2 * ease);
      const lift = Math.pow(Math.sin(Math.PI * q), 1.15);
      ankleY = this.ANKLE_GROUND_Y - 46 * lift;
      // Foot pitches down on toe-off, levels mid-swing, dorsiflexes for heel-strike
      footTiltDeg = 18 * (1 - q) - 14 * q;
    }

    const ik = this.solveLegIK(hipX, hipY, ankleX, ankleY);
    return {
      ...ik,
      footTiltDeg: footTiltDeg - ik.shinDeg,
    };
  },

  draw(api, t) {
    const els = this.els;
    const step = this.currentStep;

    // 1. Clinic corridor seamless scroll (right-to-left)
    const scrollX = (t * this.CORRIDOR_SPEED) % this.TILE_W;
    els.tileA.setAttribute('transform', `translate(${(-scrollX).toFixed(2)} 0)`);
    els.tileB.setAttribute('transform', `translate(${(this.TILE_W - scrollX).toFixed(2)} 0)`);

    // 2. Quiet independent movement: potted plant foliage gentle sway
    const swayDeg = 2.6 * Math.sin(t * 1.45) + 0.9 * Math.sin(t * 2.9);
    for (let i = 0; i < this.foliageEls.length; i++) {
      this.foliageEls[i].setAttribute(
        'transform',
        `rotate(${swayDeg.toFixed(2)} 0 -78)`
      );
    }

    // 3. Walker full-body gait cycle
    const stridePhase = (t / this.STRIDE_PERIOD) % 1;
    const stepCount = t / this.STEP_PERIOD; // continuous step index

    // Vertical hip/waist bob: 2 cycles per stride, synchronized with footfalls
    const bobY = -8.5 * Math.cos(2 * Math.PI * stepCount);
    const hipX = this.WALKER_X;
    const hipY = this.HIP_BASE_Y + bobY;

    // Subtle torso forward lean & breathing, gentle head counter-nod
    const torsoLean = 3.2 + 1.1 * Math.sin(2 * Math.PI * stepCount);
    const headNod = -1.6 * Math.sin(2 * Math.PI * stepCount) - 0.8 * Math.sin(t * 1.1);
    els.upperBody.setAttribute(
      'transform',
      `translate(${hipX} ${(hipY - 10).toFixed(2)}) rotate(${torsoLean.toFixed(2)})`
    );
    els.head.setAttribute(
      'transform',
      `translate(2 -156) rotate(${headNod.toFixed(2)})`
    );

    // Walker ground shadow expands slightly at double support
    const shadowRx = 104 + 12 * Math.cos(2 * Math.PI * stepCount);
    els.walkerShadow.setAttribute('rx', shadowRx.toFixed(1));

    // Waist sensor status LED flat pulse (step-locked)
    const ledPulse = Math.cos(2 * Math.PI * stepCount) > 0.45;
    els.sensorLed.setAttribute(
      'fill',
      ledPulse ? 'var(--sk-accent)' : 'var(--sk-accent-soft)'
    );

    // Dynamic leader line tip follows waist sensor bob cleanly
    const sensorTopY = hipY - 10 - 3 - 21;
    els.sensorLeader.setAttribute(
      'd',
      `M966 486 L996 486 L996 ${sensorTopY.toFixed(1)}`
    );
    els.sensorLeaderDot.setAttribute('cy', sensorTopY.toFixed(1));

    // Solve both legs (180 degrees out of phase)
    const nearLeg = this.legPose(stridePhase, hipX, hipY);
    const farLeg = this.legPose((stridePhase + 0.5) % 1, hipX, hipY);

    els.nearThigh.setAttribute(
      'transform',
      `translate(${hipX} ${hipY.toFixed(2)}) rotate(${nearLeg.thighDeg.toFixed(2)})`
    );
    els.nearShin.setAttribute(
      'transform',
      `translate(${nearLeg.kneeX.toFixed(2)} ${nearLeg.kneeY.toFixed(2)}) rotate(${nearLeg.shinDeg.toFixed(2)})`
    );
    els.nearShoe.setAttribute(
      'transform',
      `translate(0 124) rotate(${nearLeg.footTiltDeg.toFixed(2)})`
    );

    els.farThigh.setAttribute(
      'transform',
      `translate(${hipX} ${hipY.toFixed(2)}) rotate(${farLeg.thighDeg.toFixed(2)})`
    );
    els.farShin.setAttribute(
      'transform',
      `translate(${farLeg.kneeX.toFixed(2)} ${farLeg.kneeY.toFixed(2)}) rotate(${farLeg.shinDeg.toFixed(2)})`
    );
    els.farShoe.setAttribute(
      'transform',
      `translate(0 124) rotate(${farLeg.footTiltDeg.toFixed(2)})`
    );

    // Arms swing naturally in counter-phase to legs
    const shoulderX = hipX + 4;
    const shoulderY = hipY - 134;
    const armSwing = 24 * Math.sin(2 * Math.PI * stridePhase);
    const nearUpperDeg = armSwing;
    const nearElbowBend = -18 - 10 * Math.max(0, -Math.sin(2 * Math.PI * stridePhase));
    const nearElbowX = shoulderX - 102 * Math.sin((nearUpperDeg * Math.PI) / 180);
    const nearElbowY = shoulderY + 102 * Math.cos((nearUpperDeg * Math.PI) / 180);

    els.nearUpperArm.setAttribute(
      'transform',
      `translate(${shoulderX} ${shoulderY.toFixed(2)}) rotate(${nearUpperDeg.toFixed(2)})`
    );
    els.nearForearm.setAttribute(
      'transform',
      `translate(${nearElbowX.toFixed(2)} ${nearElbowY.toFixed(2)}) rotate(${(nearUpperDeg + nearElbowBend).toFixed(2)})`
    );

    const farUpperDeg = -armSwing;
    const farElbowBend = -18 - 10 * Math.max(0, Math.sin(2 * Math.PI * stridePhase));
    const farElbowX = shoulderX - 102 * Math.sin((farUpperDeg * Math.PI) / 180);
    const farElbowY = shoulderY + 102 * Math.cos((farUpperDeg * Math.PI) / 180);

    els.farUpperArm.setAttribute(
      'transform',
      `translate(${shoulderX} ${shoulderY.toFixed(2)}) rotate(${farUpperDeg.toFixed(2)})`
    );
    els.farForearm.setAttribute(
      'transform',
      `translate(${farElbowX.toFixed(2)} ${farElbowY.toFixed(2)}) rotate(${(farUpperDeg + farElbowBend).toFixed(2)})`
    );

    // 4. Unscaled Paper Strip & Live Trace (Steps 2 & 3 only)
    if (step >= 2) {
      els.stripGroup.setAttribute('display', 'inline');
      els.visitor.setAttribute('display', 'none'); // the paper strip runs where the visitor sat
      const tSince2 = this.stepTimes[2] !== null ? Math.max(0, t - this.stepTimes[2]) : 2;
      const reveal = this.smoothstep(0, 0.75, tSince2);
      const visibleW = Math.max(1, 994 * reveal);
      const clipX = 994 - visibleW;

      els.stripClipRect.setAttribute('x', clipX.toFixed(1));
      els.stripClipRect.setAttribute('width', visibleW.toFixed(1));
      els.traceClipRect.setAttribute('x', clipX.toFixed(1));
      els.traceClipRect.setAttribute('width', Math.max(1, visibleW - 2).toFixed(1));

      // Scroll paper perforations smoothly leftward
      const perfOffset = (t * this.CORRIDOR_SPEED) % this.PERF_SPACING;
      els.stripPerfs.setAttribute(
        'transform',
        `translate(${(-perfOffset).toFixed(2)} 0)`
      );

      // Build crisp continuous waveform path across x = 0..992
      let d = '';
      const stepX = 6;
      for (let x = 0; x <= this.STRIP_RIGHT_X; x += stepX) {
        const s = stepCount - (this.STRIP_RIGHT_X - x) / this.STEP_PX;
        const y = this.STRIP_CENTER_Y - this.traceValue(s);
        d += (x === 0 ? 'M' : 'L') + x + ' ' + y.toFixed(1) + ' ';
      }
      els.tracePath.setAttribute('d', d);

      // Update live recording stylus at sensor exit
      const liveY = this.STRIP_CENTER_Y - this.traceValue(stepCount);
      els.stylus.setAttribute(
        'transform',
        `translate(${this.STRIP_RIGHT_X} ${this.STRIP_CENTER_Y})`
      );
      els.stylusDot.setAttribute('cy', (liveY - this.STRIP_CENTER_Y).toFixed(1));
    } else {
      els.stripGroup.setAttribute('display', 'none');
      els.visitor.removeAttribute('display');
    }

    // 5. Step & Stride Bracket and Sweep Cursor (Step 3 only)
    if (step >= 3) {
      els.bracketGroup.setAttribute('display', 'inline');
      const tSince3 = this.stepTimes[3] !== null ? Math.max(0, t - this.stepTimes[3]) : 1;
      const bracketAlpha = this.smoothstep(0, 0.5, tSince3);
      els.bracketGroup.setAttribute('opacity', bracketAlpha.toFixed(3));

      // Cycle smoothly between 1-step span (bump to next bump) and 1-stride span (across two bumps)
      // Each mode lasts ~3.6s (2 strides) with a smooth 0.6s transition
      const modeCycle = (tSince3 / 3.6) % 2;
      let spanSteps;
      if (modeCycle < 0.82) {
        spanSteps = 1;
      } else if (modeCycle < 1.0) {
        spanSteps = 1 + this.smoothstep(0.82, 1.0, modeCycle);
      } else if (modeCycle < 1.82) {
        spanSteps = 2;
      } else {
        spanSteps = 2 - this.smoothstep(1.82, 2.0, modeCycle);
      }

      // Anchor right peak to a scrolling bump positioned cleanly around x = 620..809
      const frac = stepCount - Math.floor(stepCount); // 0..1
      const rightPeakIdx = Math.floor(stepCount) - 1;
      const x2 = this.STRIP_RIGHT_X - (1 + frac) * this.STEP_PX; // ~614..803
      const x1 = x2 - spanSteps * this.STEP_PX;

      const s2 = rightPeakIdx;
      const s1 = rightPeakIdx - spanSteps;
      const y2 = this.STRIP_CENTER_Y - this.traceValue(s2);
      const y1 = this.STRIP_CENTER_Y - this.traceValue(s1);

      // Update span highlight inside paper strip
      els.spanHighlight.setAttribute('x', x1.toFixed(1));
      els.spanHighlight.setAttribute('width', Math.max(4, x2 - x1).toFixed(1));
      els.spanHighlight.setAttribute('opacity', (0.65 * bracketAlpha).toFixed(3));

      // Update sweep cursor gliding across the measured span
      const sweepProg = (tSince3 * 0.72) % 1;
      const sweepX = x1 + (x2 - x1) * sweepProg;
      const sweepS = stepCount - (this.STRIP_RIGHT_X - sweepX) / this.STEP_PX;
      const sweepY = this.STRIP_CENTER_Y - this.traceValue(sweepS);
      els.sweepLine.setAttribute('x1', sweepX.toFixed(1));
      els.sweepLine.setAttribute('x2', sweepX.toFixed(1));
      els.sweepLine.setAttribute('opacity', (0.9 * bracketAlpha).toFixed(3));
      els.sweepDot.setAttribute('cx', sweepX.toFixed(1));
      els.sweepDot.setAttribute('cy', sweepY.toFixed(1));
      els.sweepDot.setAttribute('opacity', bracketAlpha.toFixed(3));

      // Peak marker dots on the trace
      els.peakDot1.setAttribute('cx', x1.toFixed(1));
      els.peakDot1.setAttribute('cy', y1.toFixed(1));
      els.peakDot1.setAttribute('opacity', bracketAlpha.toFixed(3));
      els.peakDot2.setAttribute('cx', x2.toFixed(1));
      els.peakDot2.setAttribute('cy', y2.toFixed(1));
      els.peakDot2.setAttribute('opacity', bracketAlpha.toFixed(3));

      // Dashed vertical guides and dynamic caliper bracket below the strip
      els.guide1.setAttribute('x1', x1.toFixed(1));
      els.guide1.setAttribute('x2', x1.toFixed(1));
      els.guide2.setAttribute('x1', x2.toFixed(1));
      els.guide2.setAttribute('x2', x2.toFixed(1));

      els.bracketPath.setAttribute(
        'd',
        `M${x1.toFixed(1)} 644 L${x1.toFixed(1)} 674 L${x2.toFixed(1)} 674 L${x2.toFixed(1)} 644`
      );
      els.bracketAccent.setAttribute('x1', (x1 + 8).toFixed(1));
      els.bracketAccent.setAttribute('x2', (x2 - 8).toFixed(1));

      // Center tick & label plate follow the bracket smoothly within safe bounds
      const midX = (x1 + x2) * 0.5;
      els.bracketTick.setAttribute('x1', midX.toFixed(1));
      els.bracketTick.setAttribute('x2', midX.toFixed(1));

      const labelX = Math.max(120, Math.min(540, midX - 170));
      els.stepLabelGroup.setAttribute(
        'transform',
        `translate(${labelX.toFixed(1)} 706)`
      );
    } else {
      els.bracketGroup.setAttribute('display', 'none');
      els.spanHighlight.setAttribute('opacity', '0');
      els.sweepLine.setAttribute('opacity', '0');
      els.sweepDot.setAttribute('opacity', '0');
      els.peakDot1.setAttribute('opacity', '0');
      els.peakDot2.setAttribute('opacity', '0');
    }
  },

  dispose() {
    this.els = null;
    this.foliageEls = null;
  },
});
