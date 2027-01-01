Scene.register('diagnostic-pattern-last', (function () {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const ID = 'diagnostic-pattern-last';

  // Scope geometry (exact SVG coordinates)
  const LEFT_X0 = 200;
  const RIGHT_X0 = 1144;
  const SCOPE_W = 580;
  const TOP_YMID = 442;
  const BOT_YMID = 542;
  const HALF_H = 40;
  const LEFT_MAX = 40;   // ±40 m/s²
  const RIGHT_MAX = 26;  // ±26 m/s²

  // Window & kinematics
  const WINDOW_SAMPLES = 800; // 4 bursts of 200 samples visible
  const COLS = SCOPE_W / 2;   // 290 columns of 2 px each
  const SHAFT_DEG_PER_S = 180; // 1 rev (360°) clockwise in 2 s
  const CAGE_RATIO = 0.42;
  const CAGE_DEG_PER_S = SHAFT_DEG_PER_S * CAGE_RATIO; // 75.6 deg/s
  const BALL_STEP_DEG = 45; // 8 steel balls -> 45° spacing
  // Phase-lock 200-sample bursts to ball pass rate (~336 samples/s ≈ 10 kHz / 30)
  const SAMPLES_PER_SEC = 200 / (BALL_STEP_DEG / CAGE_DEG_PER_S);
  const BURST_OFFSET = 50;
  const MAX_PEAK_LINKS = 10;

  let els = null;
  let data = null;
  let feats = null;
  let strongPeaks = [];
  let linkLines = [];
  let currentStep = 1;
  let lastText = {};
  let lastOpacity = {};

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function easeOutCubic(u) {
    const c = clamp(u, 0, 1);
    return 1 - Math.pow(1 - c, 3);
  }

  function easeOutBack(u) {
    const c = clamp(u, 0, 1);
    const c1 = 1.4;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(c - 1, 3) + c1 * Math.pow(c - 1, 2);
  }

  function sampleToX(relSample, x0) {
    return x0 + (relSample / WINDOW_SAMPLES) * SCOPE_W;
  }

  function valToY(val, yMid, maxVal) {
    const clamped = clamp(val, -maxVal, maxVal);
    return yMid - (clamped / maxVal) * HALF_H;
  }

  function computeFeatures(arr) {
    const n = arr.length;
    if (!n) return { rms: NaN, k: NaN, cf: NaN, peak: NaN };
    let sum = 0;
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      sum += v;
      sumSq += v * v;
      const av = v < 0 ? -v : v;
      if (av > peak) peak = av;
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
    const k = m2 > 0 ? m4 / (m2 * m2) : NaN;
    const cf = rms > 0 ? peak / rms : NaN;
    return { rms, k, cf, peak };
  }

  function findStrongPeaks(strongArr, clippedArr) {
    const peaks = [];
    const n = strongArr.length;
    if (!n) return peaks;
    // Bursts start at 50 and repeat every 200 samples
    for (let bStart = 40; bStart < n; bStart += 200) {
      const bEnd = Math.min(n, bStart + 180);
      let bestIdx = bStart;
      let bestAbs = 0;
      for (let i = bStart; i < bEnd; i++) {
        const av = Math.abs(strongArr[i]);
        if (av > bestAbs) {
          bestAbs = av;
          bestIdx = i;
        }
      }
      if (bestAbs > 8) {
        peaks.push({
          idx: bestIdx,
          strongVal: strongArr[bestIdx],
          clippedVal: clippedArr[bestIdx]
        });
      }
    }
    return peaks;
  }

  function buildMinMaxPath(arr, startSample, x0, yMid, maxVal) {
    const n = arr.length;
    if (!n) return '';
    const parts = new Array(COLS);
    for (let c = 0; c < COLS; c++) {
      const s0 = Math.floor(startSample + (c * WINDOW_SAMPLES) / COLS);
      let s1 = Math.floor(startSample + ((c + 1) * WINDOW_SAMPLES) / COLS);
      if (s1 <= s0) s1 = s0 + 1;
      let minV = Infinity;
      let maxV = -Infinity;
      for (let s = s0; s < s1; s++) {
        const idx = ((s % n) + n) % n;
        const v = arr[idx];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const x = (x0 + c * 2 + 1).toFixed(1);
      const yMin = valToY(minV, yMid, maxVal).toFixed(1);
      const yMax = valToY(maxV, yMid, maxVal).toFixed(1);
      parts[c] = (c === 0 ? 'M' : 'L') + x + ' ' + yMax + 'L' + x + ' ' + yMin;
    }
    return parts.join('');
  }

  function fmtVal(v) {
    if (!isFinite(v)) return '–';
    if (Math.abs(v) >= 100) return String(Math.round(v));
    return v.toFixed(1);
  }

  function setTextCached(key, el, txt) {
    if (!el || lastText[key] === txt) return;
    lastText[key] = txt;
    el.textContent = txt;
  }

  function setOpacityCached(key, el, val) {
    if (!el) return;
    const s = val.toFixed(2);
    if (lastOpacity[key] === s) return;
    lastOpacity[key] = s;
    el.setAttribute('opacity', s);
  }

  function pointOnPolyline(pts, u) {
    const c = clamp(u, 0, 1);
    let total = 0;
    const segs = [];
    for (let i = 0; i < pts.length - 1; i++) {
      const dx = pts[i + 1][0] - pts[i][0];
      const dy = pts[i + 1][1] - pts[i][1];
      const len = Math.hypot(dx, dy);
      segs.push(len);
      total += len;
    }
    let d = c * total;
    for (let i = 0; i < segs.length; i++) {
      if (d <= segs[i] || i === segs.length - 1) {
        const f = segs[i] > 0 ? d / segs[i] : 0;
        return [
          pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f,
          pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f
        ];
      }
      d -= segs[i];
    }
    return pts[pts.length - 1];
  }

  const LEFT_CABLE = [[848, 528], [848, 492], [780, 492]];
  const RIGHT_CABLE = [[1076, 528], [1076, 492], [1144, 492]];

  return {
    setup(api) {
      const q = (suffix) => api.slide.querySelector('#' + ID + '-' + suffix);
      els = {
        leftPair: q('left-pair'),
        rightPair: q('right-pair'),
        traceStrong: q('trace-strong'),
        traceClipped: q('trace-clipped'),
        traceEarly: q('trace-early'),
        traceLate: q('trace-late'),
        dotStrong: q('dot-strong'),
        dotClipped: q('dot-clipped'),
        dotEarly: q('dot-early'),
        dotLate: q('dot-late'),
        peakLinks: q('peak-links'),
        leftBeam: q('left-balance-beam'),
        rightBeam: q('right-balance-beam'),
        rightCable: q('right-cable'),
        rightAxisLink: q('right-axis-link'),
        leftK: q('left-k-val'),
        leftCF: q('left-cf-val'),
        rightK: q('right-k-val'),
        rightCF: q('right-cf-val'),
        rightRMS: q('right-rms-val'),
        rightRMSArrow: q('right-rms-arrow'),
        bearingLeft: q('bearing-left'),
        bearingLeftShaft: q('bearing-left-shaft'),
        bearingLeftCage: q('bearing-left-cage'),
        notchFlash: q('notch-flash'),
        bearingRight: q('bearing-right'),
        bearingRightShaft: q('bearing-right-shaft'),
        bearingRightCage: q('bearing-right-cage'),
        leftPulse: q('left-feed-pulse') ? q('left-feed-pulse').querySelector('circle') : null,
        rightPulse: q('right-feed-pulse') ? q('right-feed-pulse').querySelector('circle') : null
      };

      lastText = {};
      lastOpacity = {};
      linkLines = [];
      strongPeaks = [];
      data = null;
      feats = null;

      // Pre-create reusable dashed peak link lines (no DOM creation in draw)
      if (els.peakLinks) {
        while (els.peakLinks.firstChild) els.peakLinks.removeChild(els.peakLinks.firstChild);
        for (let i = 0; i < MAX_PEAK_LINKS; i++) {
          const ln = document.createElementNS(SVG_NS, 'line');
          ln.setAttribute('stroke', 'var(--sk-accent)');
          ln.setAttribute('stroke-width', '2.5');
          ln.setAttribute('stroke-dasharray', '6 5');
          ln.setAttribute('stroke-linecap', 'round');
          ln.setAttribute('opacity', '0');
          els.peakLinks.appendChild(ln);
          linkLines.push({ el: ln, active: false });
        }
      }

      if (typeof Signals !== 'undefined' && Signals &&
          Signals.strong && Signals.clipped && Signals.early && Signals.late) {
        data = {
          strong: Signals.strong,
          clipped: Signals.clipped,
          early: Signals.early,
          late: Signals.late,
          n: Signals.strong.length
        };
        feats = {
          strong: computeFeatures(data.strong),
          clipped: computeFeatures(data.clipped),
          early: computeFeatures(data.early),
          late: computeFeatures(data.late)
        };
        strongPeaks = findStrongPeaks(data.strong, data.clipped);
      }
    },

    step(n, api) {
      currentStep = n;
    },

    draw(api, t, dt) {
      if (!els) return;
      const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

      // 1. Bearings: shaft 1 rev / 2 s CW, cage + 8 balls at 0.42x shaft speed
      const shaftDeg = (t * SHAFT_DEG_PER_S) % 360;
      const cageDeg = (t * CAGE_DEG_PER_S) % 360;
      const shaftTf = 'rotate(' + shaftDeg.toFixed(2) + ')';
      const cageTf = 'rotate(' + cageDeg.toFixed(2) + ')';

      if (els.bearingLeftShaft) els.bearingLeftShaft.setAttribute('transform', shaftTf);
      if (els.bearingLeftCage) els.bearingLeftCage.setAttribute('transform', cageTf);
      if (els.bearingRightShaft) els.bearingRightShaft.setAttribute('transform', shaftTf);
      if (els.bearingRightCage) els.bearingRightCage.setAttribute('transform', cageTf);

      // Ball-pass phase at top notch (0°..45°)
      const ballPhase = ((cageDeg % BALL_STEP_DEG) + BALL_STEP_DEG) % BALL_STEP_DEG;
      const ballU = ballPhase / BALL_STEP_DEG; // 0 right at notch impact

      // Notch impact flash on left bearing
      if (els.notchFlash) {
        const flashOp = ballU < 0.28 ? Math.pow(1 - ballU / 0.28, 1.6) : 0;
        els.notchFlash.setAttribute('opacity', flashOp.toFixed(2));
      }

      // Left sensor cable pulse travels on each ball pass
      if (els.leftPulse) {
        if (ballU < 0.45) {
          const pu = ballU / 0.45;
          const pt = pointOnPolyline(LEFT_CABLE, pu);
          els.leftPulse.setAttribute('cx', pt[0].toFixed(1));
          els.leftPulse.setAttribute('cy', pt[1].toFixed(1));
          els.leftPulse.setAttribute('opacity', Math.sin(pu * Math.PI).toFixed(2));
        } else {
          els.leftPulse.setAttribute('opacity', '0');
        }
      }

      // Right sensor cable pulse streams continuously from broad rough track
      if (els.rightPulse) {
        const ru = (t * 2.1) % 1;
        const rpt = pointOnPolyline(RIGHT_CABLE, ru);
        const rOp = (currentStep >= 2 ? 0.9 : 0) * Math.sin(ru * Math.PI);
        els.rightPulse.setAttribute('cx', rpt[0].toFixed(1));
        els.rightPulse.setAttribute('cy', rpt[1].toFixed(1));
        els.rightPulse.setAttribute('opacity', rOp.toFixed(2));
      }

      // 2. Step-driven visual focus (smooth, reversible, no jump)
      const leftPairOp = currentStep === 2 ? 0.58 : 1;
      const rightPairOp = currentStep === 1 ? 0 : 1;
      const leftBearingOp = currentStep === 2 ? 0.68 : 1;
      const rightBearingOp = rightPairOp;

      setOpacityCached('leftPair', els.leftPair, leftPairOp);
      setOpacityCached('rightPair', els.rightPair, rightPairOp);
      setOpacityCached('rightCable', els.rightCable, rightPairOp);
      setOpacityCached('rightAxisLink', els.rightAxisLink, rightPairOp);
      setOpacityCached('bearingLeft', els.bearingLeft, leftBearingOp);
      setOpacityCached('bearingRight', els.bearingRight, rightBearingOp);

      // 3. Running data traces & live cursors (if Signals is available)
      if (data) {
        const n = data.n;
        const headFloat = BURST_OFFSET + t * SAMPLES_PER_SEC;
        const headSample = Math.floor(headFloat);
        const startSample = headSample - WINDOW_SAMPLES;
        const headIdx = ((headSample % n) + n) % n;

        if (els.traceStrong) {
          els.traceStrong.setAttribute('d', buildMinMaxPath(data.strong, startSample, LEFT_X0, TOP_YMID, LEFT_MAX));
        }
        if (els.traceClipped) {
          els.traceClipped.setAttribute('d', buildMinMaxPath(data.clipped, startSample, LEFT_X0, BOT_YMID, LEFT_MAX));
        }
        if (els.traceEarly) {
          els.traceEarly.setAttribute('d', buildMinMaxPath(data.early, startSample, RIGHT_X0, TOP_YMID, RIGHT_MAX));
        }
        if (els.traceLate) {
          els.traceLate.setAttribute('d', buildMinMaxPath(data.late, startSample, RIGHT_X0, BOT_YMID, RIGHT_MAX));
        }

        // Newest sample cursor dots at right edges
        if (els.dotStrong) {
          els.dotStrong.setAttribute('cy', valToY(data.strong[headIdx], TOP_YMID, LEFT_MAX).toFixed(1));
        }
        if (els.dotClipped) {
          els.dotClipped.setAttribute('cy', valToY(data.clipped[headIdx], BOT_YMID, LEFT_MAX).toFixed(1));
        }
        if (els.dotEarly) {
          els.dotEarly.setAttribute('cy', valToY(data.early[headIdx], TOP_YMID, RIGHT_MAX).toFixed(1));
        }
        if (els.dotLate) {
          els.dotLate.setAttribute('cy', valToY(data.late[headIdx], BOT_YMID, RIGHT_MAX).toFixed(1));
        }

        // 4. Dashed peak connectors between strong peaks and ±6 clipped rails
        let used = 0;
        const startMod = ((startSample % n) + n) % n;
        for (let i = 0; i < strongPeaks.length && used < MAX_PEAK_LINKS; i++) {
          const p = strongPeaks[i];
          let rel = p.idx - startMod;
          if (rel < 0) rel += n;
          if (rel >= 0 && rel <= WINDOW_SAMPLES) {
            const x = sampleToX(rel, LEFT_X0);
            const y1 = valToY(p.strongVal, TOP_YMID, LEFT_MAX);
            const y2 = valToY(p.clippedVal, BOT_YMID, LEFT_MAX);
            // Smooth edge fade near scope boundaries
            const edgeDist = Math.min(x - LEFT_X0, LEFT_X0 + SCOPE_W - x);
            const op = clamp(edgeDist / 16, 0, 1) * 0.9;
            const slot = linkLines[used++];
            const xs = x.toFixed(1);
            slot.el.setAttribute('x1', xs);
            slot.el.setAttribute('x2', xs);
            slot.el.setAttribute('y1', y1.toFixed(1));
            slot.el.setAttribute('y2', y2.toFixed(1));
            slot.el.setAttribute('opacity', op.toFixed(2));
            slot.active = true;
          }
        }
        for (let i = used; i < linkLines.length; i++) {
          if (linkLines[i].active) {
            linkLines[i].el.setAttribute('opacity', '0');
            linkLines[i].active = false;
          }
        }
      }

      // 5. Left pointer balance (K & CF tip down on clipping)
      const leftSettle = currentStep === 1 ? easeOutBack(stepElapsed / 1.0) : 1;
      const leftNudge = 1.4 * Math.exp(-ballU * 5.5) * Math.sin(ballU * 14);
      const leftAngle = 12 * leftSettle + leftNudge;
      if (els.leftBeam) {
        els.leftBeam.setAttribute('transform', 'translate(445 664) rotate(' + leftAngle.toFixed(2) + ')');
      }

      if (feats) {
        if (currentStep === 1 && stepElapsed < 0.35) {
          setTextCached('leftK', els.leftK, '–');
          setTextCached('leftCF', els.leftCF, '–');
        } else {
          const record = currentStep === 1 && stepElapsed < 1.05 ? feats.strong : feats.clipped;
          const kVal = record.k;
          const cfVal = record.cf;
          setTextCached('leftK', els.leftK, fmtVal(kVal));
          setTextCached('leftCF', els.leftCF, fmtVal(cfVal));
        }
      }

      // 6. Right pointer balance (K & CF tip down on late damage) + RMS up-arrow
      const rightActive = currentStep >= 2;
      const rightSettle = !rightActive ? 0 : (currentStep === 2 ? easeOutBack(stepElapsed / 1.0) : 1);
      const rightTremor = rightActive ? (0.7 * Math.sin(t * 5.3) + 0.4 * Math.sin(t * 9.7)) : 0;
      const rightAngle = 13 * rightSettle + rightTremor;
      if (els.rightBeam) {
        els.rightBeam.setAttribute('transform', 'translate(1358 664) rotate(' + rightAngle.toFixed(2) + ')');
      }

      if (els.rightRMSArrow) {
        if (!rightActive) {
          els.rightRMSArrow.setAttribute('transform', 'translate(1787 656)');
          setOpacityCached('rmsArrow', els.rightRMSArrow, 0.25);
        } else {
          const rise = currentStep === 2 ? easeOutCubic(stepElapsed / 0.8) : 1;
          const bob = -2.5 * Math.sin(t * 2.4);
          const yPos = lerp(656, 642, rise) + bob * rise;
          els.rightRMSArrow.setAttribute('transform', 'translate(1787 ' + yPos.toFixed(1) + ')');
          setOpacityCached('rmsArrow', els.rightRMSArrow, 1);
        }
      }

      if (feats) {
        if (!rightActive || (currentStep === 2 && stepElapsed < 0.35)) {
          setTextCached('rightK', els.rightK, '–');
          setTextCached('rightCF', els.rightCF, '–');
          setTextCached('rightRMS', els.rightRMS, '–');
        } else {
          const record = currentStep === 2 && stepElapsed < 1.05 ? feats.early : feats.late;
          const kVal = record.k;
          const cfVal = record.cf;
          const rmsVal = record.rms;
          setTextCached('rightK', els.rightK, fmtVal(kVal));
          setTextCached('rightCF', els.rightCF, fmtVal(cfVal));
          setTextCached('rightRMS', els.rightRMS, fmtVal(rmsVal));
        }
      }
    },

    dispose() {
      els = null;
      data = null;
      feats = null;
      strongPeaks = [];
      linkLines = [];
      lastText = {};
      lastOpacity = {};
    }
  };
})());
