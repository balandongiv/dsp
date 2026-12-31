Scene.register('why-tkeo', {
  setup(api) {
    const svg = api.slide.querySelector('#why-tkeo-svg');
    const q = (id) => api.slide.querySelector('#why-tkeo-' + id);

    this.stepNum = 1;
    this.el = {
      svg,
      beltCleats: q('belt-cleats'),
      rollerRear: q('roller-rear'),
      rollerFront: q('roller-front'),
      walker: q('walker'),
      upperBody: q('upper-body'),
      head: q('head'),
      torso: q('torso'),
      telemetryLed: q('telemetry-led'),
      armFar: q('arm-far'),
      forearmFar: q('forearm-far'),
      armNear: q('arm-near'),
      forearmNear: q('forearm-near'),
      thighFar: q('thigh-far'),
      shinFar: q('shin-far'),
      footFar: q('foot-far'),
      thighNear: q('thigh-near'),
      shinNear: q('shin-near'),
      footNear: q('foot-near'),
      muscleQuad: q('muscle-quad'),
      muscleQuadFill: q('muscle-quad-fill'),
      muscleHam: q('muscle-ham'),
      muscleHamFill: q('muscle-ham-fill'),
      muscleCalf: q('muscle-calf'),
      muscleCalfFill: q('muscle-calf-fill'),
      muscleTib: q('muscle-tib'),
      muscleTibFill: q('muscle-tib-fill'),
      cableThigh: q('cable-thigh'),
      cableCalf: q('cable-calf'),
      cameraLed: q('camera-led'),
      cameraRayTop: q('camera-ray-top'),
      cameraRayBot: q('camera-ray-bot'),
      visualRef: q('visual-ref'),
      eyeWhite: q('eye-white'),
      eyePupil: q('eye-pupil'),
      pencil: q('pencil'),
      step3Onset: q('step3-onset'),
      pulseQuad: q('pulse-quad'),
      pulseQuadR1: q('pulse-quad-r1'),
      pulseQuadR2: q('pulse-quad-r2'),
      pulseCalf: q('pulse-calf'),
      pulseCalfR1: q('pulse-calf-r1'),
      pulseCalfR2: q('pulse-calf-r2'),
      traceCursor: q('trace-cursor'),
      traceDot: q('trace-dot'),
    };

    // Build treadmill belt cleats once in setup()
    this.cleatCount = 16;
    this.cleatSpacing = 36;
    this.cleats = [];
    const ns = 'http://www.w3.org/2000/svg';
    if (this.el.beltCleats) {
      this.el.beltCleats.textContent = '';
      for (let i = 0; i < this.cleatCount; i++) {
        const rect = document.createElementNS(ns, 'rect');
        rect.setAttribute('y', '774');
        rect.setAttribute('width', '14');
        rect.setAttribute('height', '6');
        rect.setAttribute('rx', '2');
        rect.setAttribute('fill', 'var(--sk-pale-border)');
        this.el.beltCleats.appendChild(rect);
        this.cleats.push(rect);
      }
    }

    // Biomechanical constants (slide pixels)
    this.STRIDE_PERIOD = 1.42; // seconds per full gait cycle
    this.STANCE_FRAC = 0.58;   // 58% stance, 42% swing
    this.STRIDE_HALF = 102;    // half-stride foot travel on belt (+/-102 px)
    this.HIP_X = 1350;
    this.HIP_Y_BASE = 516;
    this.BELT_Y = 774;
    this.L_THIGH = 126;
    this.L_SHIN = 122;
    this.ANKLE_H = 12;         // ankle height above sole
    this.ROLLER_R = 19;

    // Linear belt speed matching planted foot velocity exactly (px/s)
    this.BELT_SPEED = (2 * this.STRIDE_HALF) / (this.STANCE_FRAC * this.STRIDE_PERIOD);
  },

  step(n, api) {
    this.stepNum = n;
  },

  // Smooth hermite interpolation
  smoothstep(x) {
    const c = Math.max(0, Math.min(1, x));
    return c * c * (3 - 2 * c);
  },

  // Asymmetric physiological burst envelope (sharp onset, smooth decay)
  burstEnvelope(phase, onset, peak, end) {
    let d = (phase - onset + 1) % 1;
    const rise = (peak - onset + 1) % 1;
    const total = (end - onset + 1) % 1;
    if (d > total) return 0;
    if (d < rise) {
      return this.smoothstep(d / rise);
    }
    return 1 - this.smoothstep((d - rise) / (total - rise));
  },

  // Compute ankle position, foot pitch, and 2-bone IK for a leg at gait phase u in [0,1)
  solveLeg(u, hipX, hipY) {
    const S = this.STANCE_FRAC;
    const H = this.STRIDE_HALF;
    let fx, fy, footAngle;

    if (u < S) {
      // Stance phase: foot planted and moving backward with belt at constant speed
      const p = u / S; // 0 = heel strike, 1 = toe off
      fx = hipX + H * (1 - 2 * p);
      // Slight heel-strike & toe-off vertical arch so heel/toe rolls cleanly on belt
      let lift = 0;
      if (p < 0.14) {
        const k = 1 - p / 0.14;
        footAngle = -18 * k;
        lift = 4 * k;
      } else if (p > 0.72) {
        const k = (p - 0.72) / 0.28;
        footAngle = 26 * k;
        lift = 10 * k * k;
      } else {
        footAngle = 0;
      }
      fy = this.BELT_Y - this.ANKLE_H - lift;
    } else {
      // Swing phase: smooth forward carry with knee clearance
      const p = (u - S) / (1 - S);
      const ease = 0.5 - 0.5 * Math.cos(Math.PI * p);
      fx = hipX + H * (-1 + 2 * ease);
      const arc = Math.sin(Math.PI * p);
      fy = this.BELT_Y - this.ANKLE_H - 42 * arc;
      // Dorsiflex during swing, prepare for heel strike
      footAngle = 26 * (1 - p) * (1 - p) - 18 * p * p;
    }

    // 2-bone analytical IK (knee bends forward -> +x direction)
    const dx = fx - hipX;
    const dy = fy - hipY;
    const maxReach = this.L_THIGH + this.L_SHIN - 2;
    const dist = Math.min(maxReach, Math.max(40, Math.hypot(dx, dy)));
    const baseAngle = Math.atan2(dy, dx);

    const cosA = (this.L_THIGH * this.L_THIGH + dist * dist - this.L_SHIN * this.L_SHIN) / (2 * this.L_THIGH * dist);
    const angleA = Math.acos(Math.max(-1, Math.min(1, cosA)));

    // Knee bends forward (+x), so thigh angle is less than baseAngle (rotated CCW toward +x)
    const thighRad = baseAngle - angleA;
    const kx = hipX + this.L_THIGH * Math.cos(thighRad);
    const ky = hipY + this.L_THIGH * Math.sin(thighRad);
    const shinRad = Math.atan2(fy - ky, fx - kx);

    // SVG leg parts are drawn pointing straight down (+y = pi/2), so convert to degrees relative to +y
    const thighDeg = (thighRad - Math.PI / 2) * (180 / Math.PI);
    const shinDeg = (shinRad - Math.PI / 2) * (180 / Math.PI);

    return { kx, ky, fx, fy, thighDeg, shinDeg, thighRad, shinRad, footAngle };
  },

  // Transform a local point on a rotated segment into SVG world coordinates
  localToWorld(ox, oy, deg, lx, ly) {
    const r = deg * (Math.PI / 180);
    const c = Math.cos(r);
    const s = Math.sin(r);
    return {
      x: ox + lx * c - ly * s,
      y: oy + lx * s + ly * c,
    };
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.walker) return;

    const T = this.STRIDE_PERIOD;
    const uNear = ((t / T) % 1 + 1) % 1;
    const uFar = (uNear + 0.5) % 1;

    // 1. Treadmill belt cleats & rotating rollers (exact match to planted foot speed)
    const totalSpan = this.cleatCount * this.cleatSpacing;
    const beltShift = (t * this.BELT_SPEED) % totalSpan;
    for (let i = 0; i < this.cleatCount; i++) {
      let x = 1100 + ((i * this.cleatSpacing - beltShift) % totalSpan + totalSpan) % totalSpan;
      el.beltCleats && this.cleats[i].setAttribute('x', x.toFixed(1));
    }
    const rollerDeg = -((t * this.BELT_SPEED) / this.ROLLER_R) * (180 / Math.PI);
    el.rollerRear.setAttribute('transform', `translate(1102 794) rotate(${rollerDeg.toFixed(1)})`);
    el.rollerFront.setAttribute('transform', `translate(1612 794) rotate(${rollerDeg.toFixed(1)})`);

    // 2. Walker vertical center-of-mass bobbing (double gait frequency) & quiet breathing
    const hipBob = -7 * Math.cos(4 * Math.PI * uNear);
    const hipX = this.HIP_X;
    const hipY = this.HIP_Y_BASE + hipBob;

    // Quiet independent breathing rhythm (~3.9 s period)
    const breath = Math.sin((2 * Math.PI * t) / 3.9);
    const torsoTilt = 4.5 + 1.4 * Math.sin(4 * Math.PI * uNear);
    const breathScaleX = 1 + 0.014 * breath;
    const breathScaleY = 1 + 0.008 * breath;

    el.upperBody.setAttribute(
      'transform',
      `translate(${hipX.toFixed(1)} ${hipY.toFixed(1)}) rotate(${torsoTilt.toFixed(2)})`
    );
    el.torso.setAttribute('transform', `scale(${breathScaleX.toFixed(4)} ${breathScaleY.toFixed(4)})`);

    // Head stabilizes against torso tilt
    const headCounter = -torsoTilt * 0.65 + 1.2 * Math.sin(2 * Math.PI * uNear);
    el.head.setAttribute('transform', `translate(2 -224) rotate(${headCounter.toFixed(2)})`);

    // 3. Solve Near & Far Legs via exact 2-bone IK
    const near = this.solveLeg(uNear, hipX, hipY);
    const far = this.solveLeg(uFar, hipX + 5, hipY);

    el.thighNear.setAttribute(
      'transform',
      `translate(${hipX.toFixed(1)} ${hipY.toFixed(1)}) rotate(${near.thighDeg.toFixed(2)})`
    );
    el.shinNear.setAttribute(
      'transform',
      `translate(${near.kx.toFixed(1)} ${near.ky.toFixed(1)}) rotate(${near.shinDeg.toFixed(2)})`
    );
    el.footNear.setAttribute(
      'transform',
      `translate(${near.fx.toFixed(1)} ${near.fy.toFixed(1)}) rotate(${near.footAngle.toFixed(2)})`
    );

    el.thighFar.setAttribute(
      'transform',
      `translate(${(hipX + 5).toFixed(1)} ${hipY.toFixed(1)}) rotate(${far.thighDeg.toFixed(2)})`
    );
    el.shinFar.setAttribute(
      'transform',
      `translate(${far.kx.toFixed(1)} ${far.ky.toFixed(1)}) rotate(${far.shinDeg.toFixed(2)})`
    );
    el.footFar.setAttribute(
      'transform',
      `translate(${far.fx.toFixed(1)} ${far.fy.toFixed(1)}) rotate(${far.footAngle.toFixed(2)})`
    );

    // 4. Natural opposing arm swing
    const shoulderOffsetY = -148;
    const armPhase = Math.sin(2 * Math.PI * (uNear + 0.08));
    const nearArmDeg = 24 * armPhase;
    const nearForearmDeg = -22 - 16 * Math.max(0, -armPhase);
    const farArmDeg = -24 * armPhase;
    const farForearmDeg = -22 - 16 * Math.max(0, armPhase);

    const shNearX = hipX - 4 + torsoTilt * 1.4;
    const shNearY = hipY + shoulderOffsetY;
    const shFarX = hipX + 8 + torsoTilt * 1.4;
    const shFarY = hipY + shoulderOffsetY;

    el.armNear.setAttribute(
      'transform',
      `translate(${shNearX.toFixed(1)} ${shNearY.toFixed(1)}) rotate(${nearArmDeg.toFixed(2)})`
    );
    el.forearmNear.setAttribute('transform', `translate(0 86) rotate(${nearForearmDeg.toFixed(2)})`);

    el.armFar.setAttribute(
      'transform',
      `translate(${shFarX.toFixed(1)} ${shFarY.toFixed(1)}) rotate(${farArmDeg.toFixed(2)})`
    );
    el.forearmFar.setAttribute('transform', `translate(0 84) rotate(${farForearmDeg.toFixed(2)})`);

    // 5. Muscle contraction cycle (muscles swell & darken in turn and fade again)
    // Quadriceps fires sharply at heel strike / loading response (u ~ 0.94..0.22)
    const quadAct = this.burstEnvelope(uNear, 0.94, 0.03, 0.24);
    // Calf (gastrocnemius) fires sharply at mid-to-late stance push-off (u ~ 0.26..0.54)
    const calfAct = this.burstEnvelope(uNear, 0.26, 0.36, 0.56);
    // Hamstring & tibialis subtle supporting contractions
    const hamAct = this.burstEnvelope(uNear, 0.76, 0.86, 0.98);
    const tibAct = this.burstEnvelope(uNear, 0.58, 0.70, 0.90);

    // Quad bulge & color shift to accent orange when active
    const quadSX = 1 + 0.22 * quadAct;
    const quadSY = 1 + 0.05 * quadAct;
    el.muscleQuad.setAttribute('transform', `translate(10 68) scale(${quadSX.toFixed(3)} ${quadSY.toFixed(3)})`);
    el.muscleQuadFill.setAttribute('fill', quadAct > 0.35 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    el.muscleQuadFill.setAttribute('opacity', (0.62 + 0.38 * quadAct).toFixed(2));

    // Calf bulge & color shift to accent orange when active
    const calfSX = 1 + 0.24 * calfAct;
    const calfSY = 1 + 0.05 * calfAct;
    el.muscleCalf.setAttribute('transform', `translate(-10 44) scale(${calfSX.toFixed(3)} ${calfSY.toFixed(3)})`);
    el.muscleCalfFill.setAttribute('fill', calfAct > 0.35 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    el.muscleCalfFill.setAttribute('opacity', (0.62 + 0.38 * calfAct).toFixed(2));

    // Hamstring & tibialis subtle tone change
    el.muscleHam.setAttribute('transform', `translate(-12 68) scale(${(1 + 0.1 * hamAct).toFixed(3)} 1)`);
    el.muscleHamFill.setAttribute('fill', hamAct > 0.4 ? 'var(--sk-blue-band)' : 'var(--sk-pale-strong)');
    el.muscleTib.setAttribute('transform', `translate(8 46) scale(${(1 + 0.1 * tibAct).toFixed(3)} 1)`);
    el.muscleTibFill.setAttribute('fill', tibAct > 0.4 ? 'var(--sk-blue-mid)' : 'var(--sk-pale-strong)');

    // 6. Dynamic EMG cables from thigh & calf electrodes to waist telemetry pack
    const packPt = this.localToWorld(hipX, hipY, torsoTilt, -38, -14);
    const thighElec = this.localToWorld(hipX, hipY, near.thighDeg, 10, 66);
    const calfElec = this.localToWorld(near.kx, near.ky, near.shinDeg, -11, 40);

    const sway = 8 * Math.sin(2 * Math.PI * uNear);
    const cThighX = (packPt.x + thighElec.x) * 0.5 - 26 + sway * 0.5;
    const cThighY = (packPt.y + thighElec.y) * 0.5 + 16;
    el.cableThigh.setAttribute(
      'd',
      `M${thighElec.x.toFixed(1)} ${thighElec.y.toFixed(1)} Q${cThighX.toFixed(1)} ${cThighY.toFixed(1)} ${packPt.x.toFixed(1)} ${packPt.y.toFixed(1)}`
    );

    const cCalfX = (packPt.x + calfElec.x) * 0.5 - 42 + sway;
    const cCalfY = (packPt.y + calfElec.y) * 0.5 + 24;
    el.cableCalf.setAttribute(
      'd',
      `M${calfElec.x.toFixed(1)} ${calfElec.y.toFixed(1)} Q${cCalfX.toFixed(1)} ${cCalfY.toFixed(1)} ${packPt.x.toFixed(1)} ${packPt.y.toFixed(1)}`
    );

    // 7. Quiet independent hardware LEDs (camera & telemetry pack)
    const camPulse = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin((2 * Math.PI * t) / 2.1));
    el.cameraLed.setAttribute('opacity', camPulse.toFixed(2));
    const telPulse = 0.4 + 0.6 * (0.5 + 0.5 * Math.sin((2 * Math.PI * t) / 1.65));
    el.telemetryLed.setAttribute('opacity', telPulse.toFixed(2));

    // 8. Step 2: Visual reference (eye + hand-placed mark on paper trace)
    // Strictly hidden before Step 2
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const elapsed = Math.max(0, t - stepStarted);

    if (this.stepNum < 2) {
      el.visualRef.setAttribute('visibility', 'hidden');
      el.visualRef.setAttribute('opacity', '0');
    } else {
      const refAlpha = this.stepNum === 2 ? this.smoothstep(elapsed / 0.5) : 1;
      el.visualRef.setAttribute('visibility', 'visible');
      el.visualRef.setAttribute('opacity', refAlpha.toFixed(3));

      // Subtle natural eye blink every ~4.6 s & gentle focus micro-motion toward mark
      const blinkCycle = (t % 4.6) / 4.6;
      const blinkSY = blinkCycle > 0.95 ? 0.15 + 0.85 * Math.abs((blinkCycle - 0.975) / 0.025) : 1;
      el.eyeWhite.setAttribute('transform', `scale(1 ${blinkSY.toFixed(3)})`);
      const lookX = 6 + 1.5 * Math.sin(t * 1.4);
      el.eyePupil.setAttribute('transform', `translate(${lookX.toFixed(2)} 0) scale(1 ${blinkSY.toFixed(3)})`);

      // Subtle pencil settle on Step 2 entry
      const pencilLift = this.stepNum === 2 ? (1 - refAlpha) * 14 : 0;
      el.pencil.setAttribute('transform', `translate(850 ${(704 - pencilLift).toFixed(1)}) rotate(28)`);
    }

    // 9. Step 3: Local-change onset pulses on active muscles + synchronized trace marker
    // Strictly hidden before Step 3
    if (this.stepNum < 3) {
      el.step3Onset.setAttribute('visibility', 'hidden');
      el.step3Onset.setAttribute('opacity', '0');
      el.traceCursor.setAttribute('visibility', 'hidden');
      el.traceCursor.setAttribute('opacity', '0');
    } else {
      const s3Alpha = this.smoothstep(elapsed / 0.45);
      el.step3Onset.setAttribute('visibility', 'visible');
      el.step3Onset.setAttribute('opacity', s3Alpha.toFixed(3));

      // Position & pulse quad onset ring right at thigh electrode
      el.pulseQuad.setAttribute('transform', `translate(${thighElec.x.toFixed(1)} ${thighElec.y.toFixed(1)})`);
      el.pulseQuad.setAttribute('opacity', (quadAct * 0.95).toFixed(3));
      el.pulseQuadR1.setAttribute('r', (18 + 14 * quadAct).toFixed(1));
      el.pulseQuadR2.setAttribute('r', (28 + 20 * quadAct).toFixed(1));

      // Position & pulse calf onset ring right at calf electrode
      el.pulseCalf.setAttribute('transform', `translate(${calfElec.x.toFixed(1)} ${calfElec.y.toFixed(1)})`);
      el.pulseCalf.setAttribute('opacity', (calfAct * 0.95).toFixed(3));
      el.pulseCalfR1.setAttribute('r', (16 + 14 * calfAct).toFixed(1));
      el.pulseCalfR2.setAttribute('r', (26 + 18 * calfAct).toFixed(1));

      // Synchronized trace onset pulse highlighting the rapid local change at burst start
      const burstPulse = Math.max(quadAct, calfAct);
      el.traceCursor.setAttribute('visibility', 'visible');
      el.traceCursor.setAttribute('opacity', (s3Alpha * (0.35 + 0.65 * burstPulse)).toFixed(3));
      el.traceDot.setAttribute('r', (5.5 + 3.5 * burstPulse).toFixed(1));
    }
  },

  dispose() {
    this.el = null;
    this.cleats = null;
  },
});
