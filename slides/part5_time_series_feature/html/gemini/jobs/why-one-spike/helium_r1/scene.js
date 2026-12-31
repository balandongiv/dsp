Scene.register('why-one-spike', (() => {
  const WAVE_START = 720;
  const WAVE_END = 1524;
  const WAVE_SPAN = WAVE_END - WAVE_START;
  const CURSOR_SPEED = 112;
  const BEAT_PERIOD = 0.96;
  const LYING_BREATH_PERIOD = 4.2;
  const STANDING_BREATH_PERIOD = 3.5;
  const ART_X_MIN = 1158;
  const ART_X_MAX = 1182;

  // Exact polyline vertices matching scene.svg.js paths
  const BEAT_CENTERS = [784, 936, 1088, 1240, 1392];
  const BEAT_SHAPE = [
    [-42, 762], [-36, 756], [-30, 751], [-24, 756], [-18, 762],
    [-11, 762], [-6, 773], [0, 706], [6, 780], [13, 762],
    [24, 762], [32, 750], [38, 745], [45, 750], [54, 762],
  ];
  const ART_POINTS = [
    [1152, 762], [1162, 762], [1165, 748], [1169, 662],
    [1172, 662], [1175, 788], [1180, 762], [1186, 762],
  ];

  const WAVE_PTS = [];
  WAVE_PTS.push([WAVE_START, 762]);
  for (let i = 0; i < 3; i++) {
    const cx = BEAT_CENTERS[i];
    for (let j = 0; j < BEAT_SHAPE.length; j++) {
      WAVE_PTS.push([cx + BEAT_SHAPE[j][0], BEAT_SHAPE[j][1]]);
    }
  }
  for (let j = 0; j < ART_POINTS.length; j++) {
    WAVE_PTS.push(ART_POINTS[j]);
  }
  for (let i = 3; i < BEAT_CENTERS.length; i++) {
    const cx = BEAT_CENTERS[i];
    for (let j = 0; j < BEAT_SHAPE.length; j++) {
      WAVE_PTS.push([cx + BEAT_SHAPE[j][0], BEAT_SHAPE[j][1]]);
    }
  }
  WAVE_PTS.push([WAVE_END, 762]);

  function waveY(x) {
    if (x <= WAVE_PTS[0][0]) return WAVE_PTS[0][1];
    for (let i = 0; i < WAVE_PTS.length - 1; i++) {
      const a = WAVE_PTS[i];
      const b = WAVE_PTS[i + 1];
      if (x >= a[0] && x <= b[0]) {
        const span = b[0] - a[0];
        if (span <= 0) return a[1];
        return a[1] + ((b[1] - a[1]) * (x - a[0])) / span;
      }
    }
    return WAVE_PTS[WAVE_PTS.length - 1][1];
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function easeOutCubic(v) {
    const inv = 1 - clamp01(v);
    return 1 - inv * inv * inv;
  }

  // Smooth asymmetric cardiac contraction factor (0 = relaxed, positive = squeezed)
  function heartScale(phase) {
    let s = 1.0;
    if (phase < 0.11) {
      const p = phase / 0.11;
      s = 1.0 - 0.085 * Math.sin(p * Math.PI * 0.5);
    } else if (phase < 0.25) {
      const p = (phase - 0.11) / 0.14;
      s = 0.915 + 0.115 * Math.sin(p * Math.PI * 0.5);
    } else if (phase < 0.42) {
      const p = (phase - 0.25) / 0.17;
      s = 1.03 - 0.03 * easeOutCubic(p) - 0.022 * Math.sin(p * Math.PI);
    }
    return s;
  }

  let els = null;
  let currentStep = 0;
  let prevStep = 0;
  let lastOnArtifact = null;

  return {
    setup(api) {
      const root = api.slide;
      els = {
        heart: root.querySelector('#why-one-spike-heart'),
        heartHalo: root.querySelector('#why-one-spike-heart-halo'),
        lyingChest: root.querySelector('#why-one-spike-lying-chest'),
        standingChest: root.querySelector('#why-one-spike-standing-chest'),
        lyingPulse: root.querySelector('#why-one-spike-lying-pulse'),
        standingPulse: root.querySelector('#why-one-spike-standing-pulse'),
        lyingSdnn: root.querySelector('#why-one-spike-lying-sdnn'),
        standingSdnn: root.querySelector('#why-one-spike-standing-sdnn'),
        artifactBand: root.querySelector('#why-one-spike-artifact-band'),
        artifactRing: root.querySelector('#why-one-spike-artifact-ring'),
        cursor: root.querySelector('#why-one-spike-cursor'),
        cursorBg: root.querySelector('#why-one-spike-cursor-bg'),
        cursorBand: root.querySelector('#why-one-spike-cursor-band'),
        cursorLine: root.querySelector('#why-one-spike-cursor-line'),
        cursorCap: root.querySelector('#why-one-spike-cursor-cap'),
        cursorDot: root.querySelector('#why-one-spike-cursor-dot'),
        cursorDotInner: root.querySelector('#why-one-spike-cursor-dot-inner'),
      };
      currentStep = 1;
      prevStep = 0;
      lastOnArtifact = null;
    },

    step(n, api) {
      if (n !== currentStep) {
        prevStep = currentStep;
        currentStep = n;
      }
      if (!els) return;
      // Ensure immediate deterministic state if paused or jumped on initial call
      if (api && typeof api.stepStarted === 'number') {
        lastOnArtifact = null;
      }
    },

    draw(api, t) {
      if (!els) return;

      const stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      const ramp = prevStep === 0 ? 1 : easeOutCubic((t - stepStart) / 0.55);

      // 1. Steady illustrative heart contraction and subtle halo ring
      const beatPhase = ((t % BEAT_PERIOD) + BEAT_PERIOD) % BEAT_PERIOD / BEAT_PERIOD;
      const scale = heartScale(beatPhase);
      if (els.heart) {
        const sy = 1 + (scale - 1) * 1.12;
        els.heart.setAttribute('transform', `translate(670 724) scale(${scale.toFixed(4)} ${sy.toFixed(4)})`);
      }
      if (els.heartHalo) {
        const hp = clamp01(beatPhase / 0.52);
        const hr = 50 + 16 * easeOutCubic(hp);
        const ho = hp < 0.52 ? (1 - hp) * 0.42 : 0;
        els.heartHalo.setAttribute('r', hr.toFixed(2));
        els.heartHalo.setAttribute('opacity', ho.toFixed(3));
      }

      // 2. Independent natural breathing rhythms for lying and standing persons
      const lyingBreath = Math.sin((t * Math.PI * 2) / LYING_BREATH_PERIOD);
      const standingBreath = Math.sin((t * Math.PI * 2) / STANDING_BREATH_PERIOD + 1.4);
      if (els.lyingChest) {
        els.lyingChest.setAttribute('transform', `translate(0 ${(lyingBreath * -1.8).toFixed(2)})`);
      }
      if (els.standingChest) {
        els.standingChest.setAttribute('transform', `translate(0 ${(standingBreath * -1.6).toFixed(2)})`);
      }

      // 3. Chest sensor flat pulse rings synced to cardiac cycle with subtle physiological delay
      const pulsePhaseL = ((t - 0.04) % BEAT_PERIOD + BEAT_PERIOD) % BEAT_PERIOD / BEAT_PERIOD;
      const pulsePhaseS = ((t - 0.07) % BEAT_PERIOD + BEAT_PERIOD) % BEAT_PERIOD / BEAT_PERIOD;
      if (els.lyingPulse) {
        const lp = clamp01(pulsePhaseL / 0.48);
        els.lyingPulse.setAttribute('r', (7 + 16 * easeOutCubic(lp)).toFixed(2));
        els.lyingPulse.setAttribute('opacity', (lp < 1 ? (1 - lp) * 0.65 : 0).toFixed(3));
      }
      if (els.standingPulse) {
        const sp = clamp01(pulsePhaseS / 0.48);
        els.standingPulse.setAttribute('r', (8 + 16 * easeOutCubic(sp)).toFixed(2));
        els.standingPulse.setAttribute('opacity', (sp < 1 ? (1 - sp) * 0.65 : 0).toFixed(3));
      }

      // 4. Unscaled cursor sweeping continuously right without restarting across steps
      const travel = ((t * CURSOR_SPEED + 140) % WAVE_SPAN + WAVE_SPAN) % WAVE_SPAN;
      const cx = WAVE_START + travel;
      const cy = waveY(cx);
      const edgeFade = Math.min(clamp01(travel / 28), clamp01((WAVE_SPAN - travel) / 28));
      const tx = `translate(${cx.toFixed(2)} 0)`;

      if (els.cursor) {
        els.cursor.setAttribute('transform', tx);
        els.cursor.setAttribute('opacity', edgeFade.toFixed(3));
      }
      if (els.cursorBg) {
        els.cursorBg.setAttribute('transform', tx);
        els.cursorBg.setAttribute('opacity', edgeFade.toFixed(3));
      }
      if (els.cursorDot) {
        els.cursorDot.setAttribute('cy', cy.toFixed(2));
      }
      if (els.cursorDotInner) {
        els.cursorDotInner.setAttribute('cy', cy.toFixed(2));
      }

      const onArtifact = cx >= ART_X_MIN && cx <= ART_X_MAX;
      if (onArtifact !== lastOnArtifact) {
        lastOnArtifact = onArtifact;
        if (els.cursorLine) {
          els.cursorLine.setAttribute('stroke', onArtifact ? 'var(--sk-accent)' : 'var(--sk-navy)');
        }
        if (els.cursorCap) {
          els.cursorCap.setAttribute('fill', onArtifact ? 'var(--sk-accent)' : 'var(--sk-navy)');
        }
        if (els.cursorDot) {
          els.cursorDot.setAttribute('fill', onArtifact ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
        }
        if (els.cursorBand) {
          els.cursorBand.setAttribute('fill', onArtifact ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
        }
      }

      // 5. Smooth step transitions (Step 1: RMSSD focus; Step 2: SDNN joins; Step 3: artifact focus)
      const fromSdnn = prevStep >= 2 ? 1 : 0.36;
      const toSdnn = currentStep >= 2 ? 1 : 0.36;
      const sdnnOp = prevStep === 0 ? toSdnn : fromSdnn + (toSdnn - fromSdnn) * ramp;
      if (els.lyingSdnn) els.lyingSdnn.setAttribute('opacity', sdnnOp.toFixed(3));
      if (els.standingSdnn) els.standingSdnn.setAttribute('opacity', sdnnOp.toFixed(3));

      const fromArt = prevStep >= 3 ? 1 : 0;
      const toArt = currentStep >= 3 ? 1 : 0;
      const artEmph = prevStep === 0 ? toArt : fromArt + (toArt - fromArt) * ramp;

      if (els.artifactBand) {
        const pulse = artEmph > 0.01 ? 0.08 * Math.sin(t * 2.8) * artEmph : 0;
        const bo = 0.72 + 0.24 * artEmph + pulse + (onArtifact ? 0.14 : 0);
        els.artifactBand.setAttribute('opacity', clamp01(bo).toFixed(3));
      }
      if (els.artifactRing) {
        if (artEmph > 0.02 || onArtifact) {
          const ap = ((t * 0.78) % 1 + 1) % 1;
          const ar = 7 + 14 * easeOutCubic(ap);
          const ao = (1 - ap) * 0.75 * Math.max(artEmph, onArtifact ? 0.85 : 0);
          els.artifactRing.setAttribute('r', ar.toFixed(2));
          els.artifactRing.setAttribute('opacity', ao.toFixed(3));
        } else {
          els.artifactRing.setAttribute('opacity', '0');
        }
      }
    },

    dispose() {
      els = null;
      currentStep = 0;
      prevStep = 0;
      lastOnArtifact = null;
    },
  };
})());
