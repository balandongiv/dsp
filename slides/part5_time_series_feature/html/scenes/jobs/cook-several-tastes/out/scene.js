Scene.register('cook-several-tastes', {
  els: null,
  currentStep: 1,
  lastPose: null,
  blendFrom: null,

  clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  },

  smooth(v) {
    const x = this.clamp01(v);
    return x * x * (3 - 2 * x);
  },

  lerp(a, b, u) {
    return a + (b - a) * u;
  },

  solveIK(sx, sy, hx, hy, L1, L2, bendSign) {
    const dx = hx - sx;
    const dy = hy - sy;
    let d = Math.hypot(dx, dy);
    const maxD = L1 + L2 - 0.5;
    const minD = Math.abs(L1 - L2) + 0.5;
    if (d > maxD) d = maxD;
    if (d < minD) d = minD;
    const baseAng = Math.atan2(dy, dx);
    let cosA = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d);
    if (cosA > 1) cosA = 1;
    if (cosA < -1) cosA = -1;
    const a = Math.acos(cosA);
    const upperAng = baseAng + bendSign * a;
    const ex = sx + Math.cos(upperAng) * L1;
    const ey = sy + Math.sin(upperAng) * L1;
    const foreAng = Math.atan2(hy - ey, hx - ex);
    return {
      ex,
      ey,
      upperDeg: (upperAng * 180) / Math.PI,
      foreDeg: (foreAng * 180) / Math.PI
    };
  },

  setup(api) {
    const q = (id) => api.slide.querySelector('#cook-several-tastes-' + id);
    this.els = {
      cookUpper: q('cook-upper'),
      head: q('head'),
      browL: q('brow-l'),
      browR: q('brow-r'),
      eyeL: q('eye-l'),
      eyeR: q('eye-r'),
      mouthCalm: q('mouth-calm'),
      mouthTaste: q('mouth-taste'),

      spUpper: q('sp-upper'),
      spFore: q('sp-fore'),
      spoon: q('spoon'),
      spHand: q('sp-hand'),
      spoonDrop: q('spoon-drop'),
      spoonRing: q('spoon-ring'),

      fkUpper: q('fk-upper'),
      fkFore: q('fk-fore'),
      fork: q('fork'),
      fkHand: q('fk-hand'),

      potatoBody: q('potato-body'),
      potatoShade: q('potato-shade'),
      potatoOutline: q('potato-outline'),
      potatoScores: q('potato-scores'),
      potatoSpecks: q('potato-specks'),
      potatoCreases: q('potato-creases'),
      potatoPressArc: q('potato-press-arc'),

      steam1: q('steam-1'),
      steam2: q('steam-2'),
      steam3: q('steam-3'),
      steam4: q('steam-4'),

      ripple1: q('ripple-1'),
      ripple2: q('ripple-2'),
      ripple3: q('ripple-3'),
      brothHerbs: q('broth-herbs'),

      pan1: q('pan-1'),
      pan2: q('pan-2'),
      pan3: q('pan-3'),

      ovenGlow: q('oven-glow'),
      ovenCoil: q('oven-coil'),

      row1Hi: q('row1-hi'),
      row2Hi: q('row2-hi'),
      checkTaste: q('check-taste'),
      checkTexture: q('check-texture'),

      decGroup: q('decision-group'),
      decBracket: q('dec-bracket'),
      decArrow: q('dec-arrow'),
      decHead: q('dec-head'),
      decPulse: q('dec-pulse')
    };

    this.currentStep = 1;
    this.lastPose = null;
    this.blendFrom = null;
    this.applyPose(this.computePose(1, 0, 0), 0);
  },

  step(n, api) {
    const nextStep = n >= 2 ? 2 : 1;
    if (this.lastPose && nextStep !== this.currentStep) {
      this.blendFrom = { ...this.lastPose, startT: api.stepStarted || 0 };
    } else if (!this.lastPose) {
      this.blendFrom = null;
    }
    this.currentStep = nextStep;
  },

  // Compute deterministic physical state from step index, total time t, and step elapsed time dt
  computePose(stepNum, t, stepDt) {
    const dt = Math.max(0, stepDt);
    let spoonLift = 0;      // 0 = resting in pot, 1 = raised to mouth
    let forkPress = 0;      // 0 = poised above potato, 1 = pressed down into potato
    let deform = 0;         // 0 = round dome, 1 = squished under fork tines
    let tasteHi = 0;        // 0..1 active orange highlight for Taste
    let textureHi = 0;      // 0..1 active orange highlight for Texture
    let check1 = 0;         // 0..1 stroke drawn for Taste checkbox
    let check2 = 0;         // 0..1 stroke drawn for Texture checkbox
    let decShow = 0;        // 0..1 visibility of Decision group (strictly 0 in Step 1!)
    let decDraw = 0;        // 0..1 bracket/arrow draw progress
    let decPulse = 0;       // 0..1 active Decision pulse
    let headTurn = 0;       // degrees around neck base (-left, +right)
    let headNod = 0;        // vertical px nod offset
    let browLift = 0;       // px upward eyebrow lift
    let mouthTaste = 0;     // 0..1 tasting expression blend

    if (stepNum === 1) {
      // Phase A: raise spoon to mouth (0.2 -> 1.5s), hold & taste (1.5 -> 2.4s), return (2.4 -> 3.4s)
      if (dt < 1.5) {
        spoonLift = this.smooth((dt - 0.2) / 1.3);
      } else if (dt < 2.4) {
        spoonLift = 1;
      } else if (dt < 3.4) {
        spoonLift = 1 - this.smooth((dt - 2.4) / 1.0);
      } else {
        spoonLift = 0;
      }

      // Taste reaction & checkbox 1 drawing stroke
      const tastePeak =
        dt < 1.4 ? 0 :
        dt < 1.7 ? this.smooth((dt - 1.4) / 0.3) :
        dt < 2.45 ? 1 :
        dt < 2.9 ? 1 - this.smooth((dt - 2.45) / 0.45) : 0;

      tasteHi = Math.max(tastePeak, spoonLift * 0.45);
      mouthTaste = tastePeak;
      check1 = this.smooth((dt - 1.65) / 0.55);

      // Phase B: press fork smoothly into potato (3.3 -> 4.6s), hold gently at end of Step 1
      if (dt >= 3.3) {
        forkPress = this.smooth((dt - 3.3) / 1.3);
        const pressDelay = this.clamp01((forkPress - 0.22) / 0.78);
        deform = Math.pow(pressDelay, 0.92);
        // Subtle live breathing yield while holding pressed after 5.4s
        if (dt > 5.4) {
          const micro = Math.sin((t - 5.4) * 1.9) * 0.045;
          forkPress = this.clamp01(1 + micro * 0.6);
          deform = this.clamp01(1 + micro);
        }
      }

      const texPeak = dt < 4.15 ? 0 : this.smooth((dt - 4.15) / 0.45);
      textureHi = dt < 5.8 ? texPeak : 0.45 + 0.2 * Math.sin((t - 5.8) * 1.9);
      check2 = this.smooth((dt - 4.5) / 0.55);

      // Natural head gaze, raised brows, and gentle nods
      const nodTaste = dt >= 1.6 && dt <= 2.45 ? Math.sin(((dt - 1.6) / 0.85) * Math.PI * 2) * 3.5 : 0;
      const nodTex = dt >= 4.45 && dt <= 5.25 ? Math.sin(((dt - 4.45) / 0.8) * Math.PI * 2) * 3 : 0;
      headTurn = -4.2 * spoonLift + 4.8 * forkPress;
      headNod = nodTaste + nodTex + 2.2 * Math.max(tastePeak, texPeak * 0.7);
      browLift = 5.2 * Math.max(tastePeak, texPeak * 0.9) + 1.4 * spoonLift;

      // Decision strictly invisible in Step 1
      decShow = 0;
      decDraw = 0;
      decPulse = 0;
    } else {
      // Step 2: Checkmarks already complete; Decision reveals cleanly; fork releases & motions repeat forever!
      check1 = 1;
      check2 = 1;
      decShow = this.smooth(dt / 0.35);
      decDraw = this.smooth((dt - 0.15) / 0.9);

      const cycleLen = 7.4;

      if (dt < 1.1) {
        // Initial fork release with viscoelastic potato rebound (zero jump from end of Step 1!)
        const rel = this.smooth(dt / 0.85);
        forkPress = 1 - rel;
        // Slight realistic damped spring overshoot as potato springs back
        const rebound = Math.exp(-dt * 4.5) * Math.cos(dt * 9.5);
        deform = Math.max(-0.08, Math.min(1, rebound * (1 - 0.15 * rel)));
        if (dt > 0.7) deform *= 1 - this.smooth((dt - 0.7) / 0.4);
        headTurn = 4.8 * forkPress;
        textureHi = (1 - rel) * 0.55;
      } else {
        // Repeating continuous cycle: Taste (0..3.0s) -> Texture (3.1..6.6s) -> brief calm settle (6.6..7.4s)
        const c = (dt - 1.1) % cycleLen;

        // Spoon tasting motion
        if (c < 1.25) {
          spoonLift = this.smooth(c / 1.25);
        } else if (c < 2.15) {
          spoonLift = 1;
        } else if (c < 3.1) {
          spoonLift = 1 - this.smooth((c - 2.15) / 0.95);
        } else {
          spoonLift = 0;
        }

        const tastePeak =
          c < 1.1 ? 0 :
          c < 1.38 ? this.smooth((c - 1.1) / 0.28) :
          c < 2.15 ? 1 :
          c < 2.55 ? 1 - this.smooth((c - 2.15) / 0.4) : 0;

        tasteHi = Math.max(tastePeak, spoonLift * 0.4);
        mouthTaste = tastePeak;

        // Fork press & release motion
        if (c >= 3.2 && c < 4.45) {
          forkPress = this.smooth((c - 3.2) / 1.25);
          deform = Math.pow(this.clamp01((forkPress - 0.22) / 0.78), 0.92);
        } else if (c >= 4.45 && c < 5.35) {
          forkPress = 1;
          deform = 1 + Math.sin(((c - 4.45) / 0.9) * Math.PI) * 0.05;
        } else if (c >= 5.35 && c < 6.45) {
          const r = this.smooth((c - 5.35) / 0.85);
          const u = c - 5.35;
          forkPress = 1 - r;
          const spring = Math.exp(-u * 4.8) * Math.cos(u * 10.2);
          deform = r < 0.92 ? Math.max(-0.07, spring * (1 - 0.1 * r)) : (1 - this.smooth((c - 6.15) / 0.3)) * spring;
        } else {
          forkPress = 0;
          deform = 0;
        }

        const texPeak =
          c < 4.25 ? 0 :
          c < 4.55 ? this.smooth((c - 4.25) / 0.3) :
          c < 5.35 ? 1 :
          c < 5.75 ? 1 - this.smooth((c - 5.35) / 0.4) : 0;

        textureHi = Math.max(texPeak, forkPress * 0.4);

        // Nods, gaze, brows
        const nodTaste = c >= 1.35 && c <= 2.15 ? Math.sin(((c - 1.35) / 0.8) * Math.PI * 2) * 3.4 : 0;
        const nodTex = c >= 4.45 && c <= 5.25 ? Math.sin(((c - 4.45) / 0.8) * Math.PI * 2) * 3 : 0;
        headTurn = -4.2 * spoonLift + 4.8 * forkPress;
        headNod = nodTaste + nodTex + 2.0 * Math.max(tastePeak, texPeak * 0.7);
        browLift = 5.0 * Math.max(tastePeak, texPeak * 0.85) + 1.3 * spoonLift;

        // Decision glows warmly whenever observations feed across the bracket
        const settleGlow =
          c >= 5.7 && c <= 7.3 ? Math.sin(((c - 5.7) / 1.6) * Math.PI) : 0;
        decPulse = this.clamp01(0.22 + 0.52 * settleGlow + 0.25 * Math.max(tastePeak, texPeak));
      }

      if (dt < 1.1) {
        decPulse = this.smooth(dt / 0.9) * 0.35;
      }
    }

    return {
      spoonLift,
      forkPress,
      deform,
      tasteHi,
      textureHi,
      check1,
      check2,
      decShow,
      decDraw,
      decPulse,
      headTurn,
      headNod,
      browLift,
      mouthTaste
    };
  },

  blendPoses(a, b, u) {
    const out = {};
    const keys = [
      'spoonLift', 'forkPress', 'deform', 'tasteHi', 'textureHi',
      'check1', 'check2', 'decShow', 'decDraw', 'decPulse',
      'headTurn', 'headNod', 'browLift', 'mouthTaste'
    ];
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      out[k] = this.lerp(a[k], b[k], u);
    }
    return out;
  },

  applyPose(p, t) {
    const e = this.els;
    if (!e) return;

    // 1. Quiet breathing on entire cook upper body (shoulders, head, arms together)
    const breathY = Math.sin(t * 1.48) * 2.4;
    e.cookUpper.setAttribute('transform', 'translate(0 ' + breathY.toFixed(2) + ')');

    // 2. Head turn + nod + facial expression
    e.head.setAttribute(
      'transform',
      'translate(0 ' + p.headNod.toFixed(2) + ') rotate(' + p.headTurn.toFixed(2) + ' 855 488)'
    );
    const bl = -p.browLift;
    e.browL.setAttribute('transform', 'translate(0 ' + bl.toFixed(2) + ')');
    e.browR.setAttribute('transform', 'translate(0 ' + bl.toFixed(2) + ')');

    // Gentle natural blink every ~4.7 s
    const blinkCycle = t % 4.7;
    const blinkScale =
      blinkCycle > 4.45 && blinkCycle < 4.62
        ? Math.max(0.12, Math.abs(Math.sin(((blinkCycle - 4.45) / 0.17) * Math.PI - Math.PI / 2)))
        : 1;
    e.eyeL.setAttribute('transform', 'translate(833 417) scale(1 ' + blinkScale.toFixed(2) + ')');
    e.eyeR.setAttribute('transform', 'translate(877 417) scale(1 ' + blinkScale.toFixed(2) + ')');

    e.mouthCalm.setAttribute('opacity', (1 - p.mouthTaste).toFixed(2));
    e.mouthTaste.setAttribute('opacity', p.mouthTaste.toFixed(2));

    // 3. Right arm (viewer's LEFT): Wooden spoon smoothly lifts from pot rim to lips
    const s = p.spoonLift;
    const liftArcY = -Math.sin(s * Math.PI) * 20;
    const handSx = this.lerp(562, 736, s);
    const handSy = this.lerp(508, 468, s) + liftArcY - breathY * (1 - s * 0.4);
    const spoonDeg = this.lerp(82, -6, s);

    const ikS = this.solveIK(734, 532, handSx, handSy, 102, 102, -1);
    e.spUpper.setAttribute('transform', 'translate(734 532) rotate(' + ikS.upperDeg.toFixed(2) + ')');
    e.spFore.setAttribute(
      'transform',
      'translate(' + ikS.ex.toFixed(2) + ' ' + ikS.ey.toFixed(2) + ') rotate(' + ikS.foreDeg.toFixed(2) + ')'
    );
    e.spoon.setAttribute(
      'transform',
      'translate(' + handSx.toFixed(2) + ' ' + handSy.toFixed(2) + ') rotate(' + spoonDeg.toFixed(2) + ')'
    );
    e.spHand.setAttribute(
      'transform',
      'translate(' + handSx.toFixed(2) + ' ' + handSy.toFixed(2) + ') rotate(' + (spoonDeg * 0.35).toFixed(2) + ')'
    );
    const dropOp = this.clamp01((s - 0.18) / 0.35);
    e.spoonDrop.setAttribute('opacity', dropOp.toFixed(2));
    e.spoonRing.setAttribute('opacity', (p.tasteHi * 0.92).toFixed(2));

    // 4. Left arm (viewer's RIGHT): Stainless fork presses vertically into potato
    const f = p.forkPress;
    const handFx = 1124;
    const handFy = this.lerp(520, 560, f) - breathY;
    const forkDeg = this.lerp(3, 0, f);

    const ikF = this.solveIK(976, 534, handFx, handFy, 98, 98, 1);
    e.fkUpper.setAttribute('transform', 'translate(976 534) rotate(' + ikF.upperDeg.toFixed(2) + ')');
    e.fkFore.setAttribute(
      'transform',
      'translate(' + ikF.ex.toFixed(2) + ' ' + ikF.ey.toFixed(2) + ') rotate(' + ikF.foreDeg.toFixed(2) + ')'
    );
    e.fork.setAttribute(
      'transform',
      'translate(' + handFx.toFixed(2) + ' ' + handFy.toFixed(2) + ') rotate(' + forkDeg.toFixed(2) + ')'
    );
    e.fkHand.setAttribute(
      'transform',
      'translate(' + handFx.toFixed(2) + ' ' + handFy.toFixed(2) + ') rotate(' + (forkDeg * 0.5).toFixed(2) + ')'
    );

    // 5. Deformable potato (base pinned firmly on plate well at y=694)
    const d = p.deform;
    const bulge = d * 14;         // flanks widen smoothly outward
    const crownY = 638 + d * 24;  // crown sinks under fork tines
    const sideY = 662 + d * 10;
    const xl = 1058 - bulge;
    const xr = 1190 + bulge;
    const cl = 1050 - bulge * 1.25;
    const cr = 1198 + bulge * 1.25;
    const dip = d > 0 ? d * 5.5 : 0;

    const potatoPath =
      'M' + xl.toFixed(1) + ' 694 ' +
      'C' + cl.toFixed(1) + ' ' + sideY.toFixed(1) + ' ' +
      (1076 - bulge * 0.5).toFixed(1) + ' ' + (crownY - dip * 0.35).toFixed(1) + ' ' +
      '1106 ' + (crownY + dip * 0.55).toFixed(1) + ' ' +
      'Q1124 ' + (crownY + dip * 1.45).toFixed(1) + ' ' +
      '1142 ' + (crownY + dip * 0.55).toFixed(1) + ' ' +
      'C' + (1172 + bulge * 0.5).toFixed(1) + ' ' + (crownY - dip * 0.35).toFixed(1) + ' ' +
      cr.toFixed(1) + ' ' + sideY.toFixed(1) + ' ' +
      xr.toFixed(1) + ' 694 Z';

    const shadePath =
      'M' + (xl + 2).toFixed(1) + ' 684 ' +
      'Q1124 ' + (691 + d * 2).toFixed(1) + ' ' + (xr - 2).toFixed(1) + ' 684 ' +
      'L' + xr.toFixed(1) + ' 694 H' + xl.toFixed(1) + ' Z';

    const scorePath =
      'M' + (1098 - bulge * 0.45).toFixed(1) + ' ' + (648 + d * 21).toFixed(1) +
      ' Q1124 ' + (654 + d * 24).toFixed(1) + ' ' + (1150 + bulge * 0.45).toFixed(1) + ' ' + (648 + d * 21).toFixed(1) +
      ' M' + (1104 - bulge * 0.35).toFixed(1) + ' ' + (658 + d * 17).toFixed(1) +
      ' Q1124 ' + (662 + d * 20).toFixed(1) + ' ' + (1144 + bulge * 0.35).toFixed(1) + ' ' + (658 + d * 17).toFixed(1);

    e.potatoBody.setAttribute('d', potatoPath);
    e.potatoOutline.setAttribute('d', potatoPath);
    e.potatoShade.setAttribute('d', shadePath);
    e.potatoScores.setAttribute('d', scorePath);

    const sxScale = 1 + d * 0.14;
    const syScale = 1 - d * 0.18;
    e.potatoSpecks.setAttribute(
      'transform',
      'translate(1124 694) scale(' + sxScale.toFixed(3) + ' ' + syScale.toFixed(3) + ') translate(-1124 -694)'
    );

    const pressOp = this.clamp01((d - 0.14) / 0.45);
    e.potatoCreases.setAttribute('opacity', pressOp.toFixed(2));
    e.potatoPressArc.setAttribute('opacity', (pressOp * 0.92).toFixed(2));
    e.potatoPressArc.setAttribute(
      'd',
      'M' + (1094 - bulge * 0.25).toFixed(1) + ' ' + (crownY + 4).toFixed(1) +
      ' Q1124 ' + (crownY + 18 + d * 6).toFixed(1) + ' ' +
      (1154 + bulge * 0.25).toFixed(1) + ' ' + (crownY + 4).toFixed(1)
    );

    // 6. Quiet continuous steam plumes (4 independent waves rising strictly below p1!)
    const steams = [
      { el: e.steam1, phase: 0.0, speed: 0.34, amp: 8, baseOp: 0.62 },
      { el: e.steam2, phase: 0.35, speed: 0.29, amp: 9, baseOp: 0.72 },
      { el: e.steam3, phase: 0.68, speed: 0.38, amp: 7, baseOp: 0.56 },
      { el: e.steam4, phase: 0.19, speed: 0.31, amp: 6, baseOp: 0.48 }
    ];
    for (let i = 0; i < steams.length; i++) {
      const st = steams[i];
      const u = (t * st.speed + st.phase) % 1;
      const dy = -u * 26;
      const dx = Math.sin(t * 1.4 + st.phase * 6.28) * st.amp;
      const fade = Math.sin(u * Math.PI);
      st.el.setAttribute('transform', 'translate(' + dx.toFixed(1) + ' ' + dy.toFixed(1) + ')');
      st.el.setAttribute('opacity', (0.14 + fade * st.baseOp).toFixed(2));
    }

    // 7. Simmering broth ripples & gently drifting herbs
    const r1 = (t * 0.55) % 1;
    const r2 = (t * 0.48 + 0.42) % 1;
    const r3 = (t * 0.41 + 0.73) % 1;
    e.ripple1.setAttribute('rx', (10 + r1 * 34).toFixed(1));
    e.ripple1.setAttribute('ry', (2 + r1 * 5).toFixed(1));
    e.ripple1.setAttribute('opacity', ((1 - r1) * 0.75).toFixed(2));
    e.ripple2.setAttribute('rx', (8 + r2 * 28).toFixed(1));
    e.ripple2.setAttribute('ry', (1.8 + r2 * 4.2).toFixed(1));
    e.ripple2.setAttribute('opacity', ((1 - r2) * 0.65).toFixed(2));
    e.ripple3.setAttribute('rx', (12 + r3 * 36).toFixed(1));
    e.ripple3.setAttribute('ry', (2 + r3 * 5.2).toFixed(1));
    e.ripple3.setAttribute('opacity', ((1 - r3) * 0.55).toFixed(2));
    e.brothHerbs.setAttribute(
      'transform',
      'translate(' + (Math.sin(t * 0.9) * 3.5).toFixed(1) + ' ' + (Math.cos(t * 1.3) * 1.1).toFixed(1) + ')'
    );

    // 8. Hanging pans subtle independent air-draft sway
    e.pan1.setAttribute('transform', 'translate(324 412) rotate(' + (Math.sin(t * 1.15) * 1.7).toFixed(2) + ')');
    e.pan2.setAttribute('transform', 'translate(394 412) rotate(' + (Math.sin(t * 0.92 + 1.8) * 1.3).toFixed(2) + ')');
    e.pan3.setAttribute('transform', 'translate(438 412) rotate(' + (Math.sin(t * 1.48 + 3.2) * 2.1).toFixed(2) + ')');

    // 9. Oven warm window pulse (flat opacity breath only)
    const heat = 0.5 + 0.5 * Math.sin(t * 1.05);
    e.ovenGlow.setAttribute('opacity', (0.14 + heat * 0.14).toFixed(2));
    e.ovenCoil.setAttribute('opacity', (0.55 + heat * 0.3).toFixed(2));

    // 10. Slate rows, ticks, and Step 2 Decision reveal
    e.row1Hi.setAttribute('opacity', (p.tasteHi * 0.85).toFixed(2));
    e.row2Hi.setAttribute('opacity', (p.textureHi * 0.85).toFixed(2));
    e.checkTaste.setAttribute('stroke-dashoffset', (1 - p.check1).toFixed(3));
    e.checkTexture.setAttribute('stroke-dashoffset', (1 - p.check2).toFixed(3));

    e.decGroup.setAttribute('opacity', p.decShow.toFixed(2));
    const brkProg = this.clamp01(p.decDraw / 0.55);
    const arrProg = this.clamp01((p.decDraw - 0.45) / 0.45);
    e.decBracket.setAttribute('stroke-dashoffset', (1 - brkProg).toFixed(3));
    e.decArrow.setAttribute('stroke-dashoffset', (1 - arrProg).toFixed(3));
    e.decHead.setAttribute('opacity', this.clamp01((p.decDraw - 0.78) / 0.22).toFixed(2));
    e.decPulse.setAttribute('opacity', (p.decPulse * p.decShow).toFixed(2));
  },

  draw(api, t) {
    if (!this.els) return;
    const stepDt = t - (api.stepStarted || 0);
    let pose = this.computePose(this.currentStep, t, stepDt);

    // Smooth cross-fade if user advances/returns mid-motion
    if (this.blendFrom) {
      const u = (t - this.blendFrom.startT) / 0.42;
      if (u >= 1) {
        this.blendFrom = null;
      } else {
        pose = this.blendPoses(this.blendFrom, pose, this.smooth(u));
      }
    }

    this.lastPose = pose;
    this.applyPose(pose, t);
  },

  dispose() {
    this.els = null;
    this.lastPose = null;
    this.blendFrom = null;
  }
});
