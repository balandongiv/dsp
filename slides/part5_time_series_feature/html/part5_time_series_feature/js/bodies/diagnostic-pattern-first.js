(function () {
  'use strict';

  const ID = 'diagnostic-pattern-first';
  const X0 = 448;
  const W = 1152;
  const COL_W = 2;
  const COLS = W / COL_W; // 576 columns per 1 s window
  const GRID_STEP = 115.2; // 0.1 s grid pitch in px
  const Y_MAX = 26;
  const HALF_H = 31.2; // ±26 m/s² -> ±31.2 px inside 68 px strip (+25 -> -30 px)
  const CY_HEALTHY = 440;
  const CY_EARLY = 516;
  const CY_GLITCH = 592;

  // Bearing kinematics: shaft clockwise once in 2 s (180 deg/s),
  // cage + 8 balls at 0.42 of shaft speed (75.6 deg/s -> 1 ball pass every 0.5952 s).
  // Advancing 10000-sample (1 s) record at 336 samples/s (~30x slowdown) locks
  // every 200-sample (0.02 s) early burst at the right pen to each 6 o'clock ball pass.
  const SHAFT_DEG_PER_S = 180;
  const CAGE_DEG_PER_S = 180 * 0.42; // 75.6 deg/s
  const SAMPLES_PER_S = 336;
  const BURST_START = 50;
  const BURST_PERIOD = 200;

  let els = null;
  let recHealthy = null;
  let recEarly = null;
  let recGlitch = null;
  let sampleCount = 0;
  let glitchIdx = -1;
  let glitchVal = 0;
  let curStep = 1;

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function easeOut(v) {
    const u = clamp01(v);
    const inv = 1 - u;
    return 1 - inv * inv * inv;
  }

  function idxToX(idx, n) {
    return X0 + (idx / n) * W;
  }

  function valToY(cy, v) {
    let y = cy - (v / Y_MAX) * HALF_H;
    const minY = cy - 32.5;
    const maxY = cy + 32.5;
    if (y < minY) y = minY;
    if (y > maxY) y = maxY;
    return y;
  }

  function computeFeatures(arr) {
    const n = arr.length;
    if (!n) return { rms: 0, k: 0, cf: 0, peak: 0, peakIdx: 0 };
    let sum = 0;
    let sumSq = 0;
    let peak = 0;
    let peakIdx = 0;
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      sum += v;
      sumSq += v * v;
      const a = v < 0 ? -v : v;
      if (a > peak) {
        peak = a;
        peakIdx = i;
      }
    }
    const mean = sum / n;
    const rms = Math.sqrt(sumSq / n);
    let m2 = 0;
    let m4 = 0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mean;
      const d2 = d * d;
      m2 += d2;
      m4 += d2 * d2;
    }
    m2 /= n;
    m4 /= n;
    const k = m2 > 0 ? m4 / (m2 * m2) : 0;
    const cf = rms > 0 ? peak / rms : 0;
    return { rms: rms, k: k, cf: cf, peak: peak, peakIdx: peakIdx };
  }

  // Build a 2-period (2304 px) min/max envelope path in setup so every sample is preserved
  // and scrolling is a single transform inside the clipPath.
  function buildTwoPeriodPath(arr, cy) {
    const n = arr.length;
    if (!n) return '';
    const totalCols = COLS * 2;
    const parts = new Array(totalCols);
    for (let c = 0; c < totalCols; c++) {
      const i0 = Math.floor((c * n) / COLS);
      const i1 = Math.floor(((c + 1) * n) / COLS);
      let vmin = Infinity;
      let vmax = -Infinity;
      for (let i = i0; i < i1; i++) {
        const v = arr[i % n];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
      }
      const x = (X0 + c * COL_W + COL_W * 0.5).toFixed(1);
      const yTop = valToY(cy, vmax).toFixed(1);
      const yBot = valToY(cy, vmin).toFixed(1);
      parts[c] = (c === 0 ? 'M' : 'L') + x + ' ' + yTop + 'L' + x + ' ' + yBot;
    }
    return parts.join('');
  }

  // Highlight columns in Early impacts that exceed the healthy baseline peak
  function buildBurstAccentPath(arr, cy, threshold) {
    const n = arr.length;
    if (!n) return '';
    const totalCols = COLS * 2;
    const parts = [];
    for (let c = 0; c < totalCols; c++) {
      const i0 = Math.floor((c * n) / COLS);
      const i1 = Math.floor(((c + 1) * n) / COLS);
      let vmin = Infinity;
      let vmax = -Infinity;
      for (let i = i0; i < i1; i++) {
        const v = arr[i % n];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
      }
      if (vmax > threshold || vmin < -threshold) {
        const x = (X0 + c * COL_W + COL_W * 0.5).toFixed(1);
        const yTop = valToY(cy, vmax).toFixed(1);
        const yBot = valToY(cy, vmin).toFixed(1);
        parts.push('M' + x + ' ' + yTop + 'L' + x + ' ' + yBot);
      }
    }
    return parts.join('');
  }

  function setArrowDef(groupEl, ratio, upDefId) {
    if (!groupEl) return;
    const useEl = groupEl.querySelector('use');
    if (!useEl) return;
    let href = '#' + ID + '-def-arrow-level';
    if (ratio >= 1.6) {
      href = '#' + ID + '-' + upDefId;
    } else if (ratio >= 1.06) {
      href = '#' + ID + '-def-arrow-up-mild';
    }
    useEl.setAttribute('href', href);
  }

  function peakNearHead(arr, headIdx, span) {
    const n = arr.length;
    if (!n) return 0;
    let best = 0;
    let bestAbs = -1;
    for (let k = -span; k <= 0; k++) {
      const idx = (((headIdx + k) % n) + n) % n;
      const v = arr[idx];
      const a = v < 0 ? -v : v;
      if (a > bestAbs) {
        bestAbs = a;
        best = v;
      }
    }
    return best;
  }

  Scene.register(ID, {
    setup: function (api) {
      const q = function (suffix) {
        return api.slide.querySelector('#' + ID + '-' + suffix);
      };

      els = {
        rowHealthy: q('row-healthy'),
        rowEarly: q('row-early'),
        rowGlitch: q('row-glitch'),
        shaftHealthy: q('shaft-healthy'),
        shaftEarly: q('shaft-early'),
        shaftGlitch: q('shaft-glitch'),
        cageHealthy: q('cage-healthy'),
        cageEarly: q('cage-early'),
        cageGlitch: q('cage-glitch'),
        impactFlash: q('impact-flash'),
        paperHealthy: q('paper-healthy'),
        paperEarly: q('paper-early'),
        paperGlitch: q('paper-glitch'),
        traceHealthy: q('trace-healthy'),
        traceEarly: q('trace-early'),
        traceEarlyAccent: q('trace-early-accent'),
        traceGlitch: q('trace-glitch'),
        glitchSpike: q('glitch-spike'),
        glitchDot: q('glitch-dot'),
        penHealthy: q('pen-healthy'),
        penEarly: q('pen-early'),
        penGlitch: q('pen-glitch'),
        arrowHealthyRms: q('arrow-healthy-rms'),
        arrowHealthyK: q('arrow-healthy-k'),
        arrowHealthyCf: q('arrow-healthy-cf'),
        arrowEarlyRms: q('arrow-early-rms'),
        arrowEarlyK: q('arrow-early-k'),
        arrowEarlyCf: q('arrow-early-cf'),
        arrowGlitchRms: q('arrow-glitch-rms'),
        arrowGlitchK: q('arrow-glitch-k'),
        arrowGlitchCf: q('arrow-glitch-cf')
      };

      curStep = 1;
      recHealthy = null;
      recEarly = null;
      recGlitch = null;
      sampleCount = 0;
      glitchIdx = -1;
      glitchVal = 0;

      if (typeof Signals === 'undefined' || !Signals) return;
      if (!Signals.healthy || !Signals.early || !Signals.glitch) return;

      recHealthy = Signals.healthy;
      recEarly = Signals.early;
      recGlitch = Signals.glitch;
      sampleCount = recHealthy.length;

      // Compute summary features once from the full records
      const fHealthy = computeFeatures(recHealthy);
      const fEarly = computeFeatures(recEarly);
      const fGlitch = computeFeatures(recGlitch);

      // Drive arrow glyphs from computed feature ratios relative to healthy baseline
      if (fHealthy.rms > 0 && fHealthy.k > 0 && fHealthy.cf > 0) {
        setArrowDef(els.arrowHealthyRms, 1, 'def-arrow-up-blue');
        setArrowDef(els.arrowHealthyK, 1, 'def-arrow-up-blue');
        setArrowDef(els.arrowHealthyCf, 1, 'def-arrow-up-blue');

        setArrowDef(els.arrowEarlyRms, fEarly.rms / fHealthy.rms, 'def-arrow-up-blue');
        setArrowDef(els.arrowEarlyK, fEarly.k / fHealthy.k, 'def-arrow-up-blue');
        setArrowDef(els.arrowEarlyCf, fEarly.cf / fHealthy.cf, 'def-arrow-up-blue');

        setArrowDef(els.arrowGlitchRms, fGlitch.rms / fHealthy.rms, 'def-arrow-up-accent');
        setArrowDef(els.arrowGlitchK, fGlitch.k / fHealthy.k, 'def-arrow-up-accent');
        setArrowDef(els.arrowGlitchCf, fGlitch.cf / fHealthy.cf, 'def-arrow-up-accent');
      }

      // Build static two-period waveform paths (all samples included, 2 px min/max columns)
      if (els.traceHealthy) {
        els.traceHealthy.setAttribute('d', buildTwoPeriodPath(recHealthy, CY_HEALTHY));
      }
      if (els.traceEarly) {
        els.traceEarly.setAttribute('d', buildTwoPeriodPath(recEarly, CY_EARLY));
      }
      if (els.traceEarlyAccent) {
        els.traceEarlyAccent.setAttribute(
          'd',
          buildBurstAccentPath(recEarly, CY_EARLY, fHealthy.peak + 0.5)
        );
      }
      if (els.traceGlitch) {
        els.traceGlitch.setAttribute('d', buildTwoPeriodPath(recGlitch, CY_GLITCH));
      }

      // Locate the single tall glitch sample directly from Signals.glitch
      glitchIdx = fGlitch.peakIdx;
      glitchVal = recGlitch[glitchIdx];
      if (els.glitchSpike && sampleCount > 0) {
        const gx1 = idxToX(glitchIdx, sampleCount);
        const gx2 = gx1 + W;
        const gy = valToY(CY_GLITCH, glitchVal);
        els.glitchSpike.setAttribute(
          'd',
          'M' + gx1.toFixed(1) + ' ' + CY_GLITCH +
          'L' + gx1.toFixed(1) + ' ' + gy.toFixed(1) +
          'M' + gx2.toFixed(1) + ' ' + CY_GLITCH +
          'L' + gx2.toFixed(1) + ' ' + gy.toFixed(1)
        );
      }
    },

    step: function (n) {
      curStep = n;
    },

    draw: function (api, t) {
      if (!els) return;

      const elapsed = Math.max(0, t - (api.stepStarted || 0));

      // 1. Bearing rotations (continuous, identical across all three rows)
      const shaftDeg = ((t * SHAFT_DEG_PER_S) % 360).toFixed(2);
      const burstPhase = (t * SAMPLES_PER_S - BURST_START) / BURST_PERIOD;
      const cageDeg = (((burstPhase * 45) % 360) + 360) % 360;
      const shaftTf = 'rotate(' + shaftDeg + ')';
      const cageTf = 'rotate(' + cageDeg.toFixed(2) + ')';

      if (els.shaftHealthy) els.shaftHealthy.setAttribute('transform', shaftTf);
      if (els.shaftEarly) els.shaftEarly.setAttribute('transform', shaftTf);
      if (els.shaftGlitch) els.shaftGlitch.setAttribute('transform', shaftTf);

      if (els.cageHealthy) els.cageHealthy.setAttribute('transform', cageTf);
      if (els.cageEarly) els.cageEarly.setAttribute('transform', cageTf);
      if (els.cageGlitch) els.cageGlitch.setAttribute('transform', cageTf);

      // Impact flash at 6 o'clock notch whenever a ball crosses it
      if (els.impactFlash) {
        const p = ((burstPhase % 1) + 1) % 1;
        const flashOp = p < 0.28 ? Math.pow(1 - p / 0.28, 2) : 0;
        els.impactFlash.setAttribute('opacity', flashOp.toFixed(3));
      }

      // 2. Aligned streaming strips (time left -> right, newest sample at right edge x=1600)
      const totalSamples = sampleCount || 10000;
      const headFloat = ((t * SAMPLES_PER_S) % totalSamples + totalSamples) % totalSamples;
      const shiftPx = (headFloat / totalSamples) * W;
      const paperShift = ((shiftPx % GRID_STEP) + GRID_STEP) % GRID_STEP;

      const paperTf = 'translate(' + (-paperShift).toFixed(2) + ' 0)';
      const traceTf = 'translate(' + (-shiftPx).toFixed(2) + ' 0)';

      if (els.paperHealthy) els.paperHealthy.setAttribute('transform', paperTf);
      if (els.paperEarly) els.paperEarly.setAttribute('transform', paperTf);
      if (els.paperGlitch) els.paperGlitch.setAttribute('transform', paperTf);

      if (els.traceHealthy) els.traceHealthy.setAttribute('transform', traceTf);
      if (els.traceEarly) els.traceEarly.setAttribute('transform', traceTf);
      if (els.traceEarlyAccent) els.traceEarlyAccent.setAttribute('transform', traceTf);
      if (els.traceGlitch) els.traceGlitch.setAttribute('transform', traceTf);
      if (els.glitchSpike) els.glitchSpike.setAttribute('transform', traceTf);

      // 3. Moving chart recorder pens at right edge (x = 1598)
      if (sampleCount > 0) {
        const headIdx = Math.floor(headFloat) % sampleCount;
        const yPenH = valToY(CY_HEALTHY, peakNearHead(recHealthy, headIdx, 8));
        const yPenE = valToY(CY_EARLY, peakNearHead(recEarly, headIdx, 8));
        const yPenG = valToY(CY_GLITCH, peakNearHead(recGlitch, headIdx, 8));

        if (els.penHealthy) els.penHealthy.setAttribute('transform', 'translate(1598 ' + yPenH.toFixed(1) + ')');
        if (els.penEarly) els.penEarly.setAttribute('transform', 'translate(1598 ' + yPenE.toFixed(1) + ')');
        if (els.penGlitch) els.penGlitch.setAttribute('transform', 'translate(1598 ' + yPenG.toFixed(1) + ')');
      }

      // 4. Glitch marker dot tracking the single orange spike across the aligned 1 s window
      if (els.glitchDot && sampleCount > 0 && glitchIdx >= 0) {
        const rawX = idxToX(glitchIdx, sampleCount) - shiftPx;
        const visX = X0 + ((((rawX - X0) % W) + W) % W);
        const visY = valToY(CY_GLITCH, glitchVal);
        els.glitchDot.setAttribute('cx', visX.toFixed(1));
        els.glitchDot.setAttribute('cy', visY.toFixed(1));
      }

      // 5. Step-driven visibility & focal emphasis (pure function of curStep and elapsed)
      if (curStep <= 1) {
        const intro = easeOut(elapsed / 0.4);
        if (els.rowGlitch) els.rowGlitch.setAttribute('opacity', '0');
        if (els.traceEarlyAccent) els.traceEarlyAccent.setAttribute('opacity', (0.85 * intro).toFixed(3));
        if (els.glitchDot) els.glitchDot.setAttribute('opacity', '0');

        const arrowOp = easeOut(elapsed / 0.45).toFixed(3);
        if (els.arrowHealthyRms) els.arrowHealthyRms.setAttribute('opacity', arrowOp);
        if (els.arrowHealthyK) els.arrowHealthyK.setAttribute('opacity', arrowOp);
        if (els.arrowHealthyCf) els.arrowHealthyCf.setAttribute('opacity', arrowOp);
        if (els.arrowEarlyRms) els.arrowEarlyRms.setAttribute('opacity', arrowOp);
        if (els.arrowEarlyK) els.arrowEarlyK.setAttribute('opacity', arrowOp);
        if (els.arrowEarlyCf) els.arrowEarlyCf.setAttribute('opacity', arrowOp);
        if (els.arrowGlitchRms) els.arrowGlitchRms.setAttribute('opacity', '0');
        if (els.arrowGlitchK) els.arrowGlitchK.setAttribute('opacity', '0');
        if (els.arrowGlitchCf) els.arrowGlitchCf.setAttribute('opacity', '0');
      } else if (curStep === 2) {
        const reveal = easeOut(elapsed / 0.45);
        const fadeAccent = 1 - easeOut(elapsed / 0.35);
        const glitchArrowOp = easeOut((elapsed - 0.12) / 0.38).toFixed(3);

        if (els.rowGlitch) els.rowGlitch.setAttribute('opacity', reveal.toFixed(3));
        if (els.traceEarlyAccent) els.traceEarlyAccent.setAttribute('opacity', (0.85 * fadeAccent).toFixed(3));
        if (els.glitchDot) {
          els.glitchDot.setAttribute('opacity', reveal.toFixed(3));
          els.glitchDot.setAttribute('r', (5.2 + 1.1 * Math.sin(t * 5.2)).toFixed(2));
        }

        if (els.arrowHealthyRms) els.arrowHealthyRms.setAttribute('opacity', '1');
        if (els.arrowHealthyK) els.arrowHealthyK.setAttribute('opacity', '1');
        if (els.arrowHealthyCf) els.arrowHealthyCf.setAttribute('opacity', '1');
        if (els.arrowEarlyRms) els.arrowEarlyRms.setAttribute('opacity', '1');
        if (els.arrowEarlyK) els.arrowEarlyK.setAttribute('opacity', '1');
        if (els.arrowEarlyCf) els.arrowEarlyCf.setAttribute('opacity', '1');
        if (els.arrowGlitchRms) els.arrowGlitchRms.setAttribute('opacity', glitchArrowOp);
        if (els.arrowGlitchK) els.arrowGlitchK.setAttribute('opacity', glitchArrowOp);
        if (els.arrowGlitchCf) els.arrowGlitchCf.setAttribute('opacity', glitchArrowOp);
      } else {
        const settle = easeOut(elapsed / 0.4);
        if (els.rowGlitch) els.rowGlitch.setAttribute('opacity', '1');
        if (els.traceEarlyAccent) els.traceEarlyAccent.setAttribute('opacity', (0.28 * settle).toFixed(3));
        if (els.glitchDot) {
          els.glitchDot.setAttribute('opacity', '1');
          els.glitchDot.setAttribute('r', '5');
        }

        if (els.arrowHealthyRms) els.arrowHealthyRms.setAttribute('opacity', '1');
        if (els.arrowHealthyK) els.arrowHealthyK.setAttribute('opacity', '1');
        if (els.arrowHealthyCf) els.arrowHealthyCf.setAttribute('opacity', '1');
        if (els.arrowEarlyRms) els.arrowEarlyRms.setAttribute('opacity', '1');
        if (els.arrowEarlyK) els.arrowEarlyK.setAttribute('opacity', '1');
        if (els.arrowEarlyCf) els.arrowEarlyCf.setAttribute('opacity', '1');
        if (els.arrowGlitchRms) els.arrowGlitchRms.setAttribute('opacity', '1');
        if (els.arrowGlitchK) els.arrowGlitchK.setAttribute('opacity', '1');
        if (els.arrowGlitchCf) els.arrowGlitchCf.setAttribute('opacity', '1');
      }
    },

    dispose: function () {
      els = null;
      recHealthy = null;
      recEarly = null;
      recGlitch = null;
      sampleCount = 0;
      glitchIdx = -1;
      glitchVal = 0;
    }
  });
})();
