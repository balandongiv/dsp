(function () {
  var SLIDE_ID = 'late-vibration-signal';
  var SVG_NS = 'http://www.w3.org/2000/svg';

  var SCOPE_X0 = 340;
  var SCOPE_W = 1280;
  var SCOPE_X1 = 1620;

  var EARLY_Y_TOP = 304;
  var EARLY_Y_ZERO = 364;
  var EARLY_Y_BOT = 424;

  var LATE_Y_TOP = 508;
  var LATE_Y_ZERO = 568;
  var LATE_Y_BOT = 628;

  var HALF_H = 60;
  var RMS_COLUMN_SCALE = HALF_H / 8;
  var Y_MAX = 26;

  var COL_W = 2;
  var COLS_PER_REC = SCOPE_W / COL_W;
  var NUM_CHUNKS = 5;
  var COLS_PER_CHUNK = COLS_PER_REC / NUM_CHUNKS;
  var CHUNK_PX = COLS_PER_CHUNK * COL_W;
  var WINDOW_CHUNKS = NUM_CHUNKS + 1;
  var WINDOW_COLS = WINDOW_CHUNKS * COLS_PER_CHUNK;

  var SHAFT_DEG_PER_SEC = 180;
  var CAGE_RATIO = 0.42;
  var CAGE_DEG_PER_SEC = SHAFT_DEG_PER_SEC * CAGE_RATIO;
  var BALL_COUNT = 8;
  var BALL_SPACING_DEG = 360 / BALL_COUNT;
  var BALL_PASS_PERIOD = BALL_SPACING_DEG / CAGE_DEG_PER_SEC;

  var FIRST_BURST_SAMPLE = 50;
  var BURST_PERIOD_SAMPLES = 200;
  var SAMPLES_PER_SEC = BURST_PERIOD_SAMPLES / BALL_PASS_PERIOD;
  var INITIAL_PASS_OFFSET = 0.72;

  var CABLE_X0 = 243;
  var CABLE_X1 = 338;
  var EARLY_CABLE_Y = 332;
  var LATE_CABLE_Y = 536;

  var refs = null;
  var createdNodes = [];
  var currentStep = 1;
  var fallbackStepStart = 0;
  var lastT = 0;

  var earlyTrack = null;
  var lateTrack = null;
  var earlyStats = null;
  var lateStats = null;
  var earlyBursts = [];
  var earlyBurstWindows = [];
  var lateChatterAngles = [];
  var hasEarly = false;
  var hasLate = false;

  var cache = {};

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function easeOutCubic(p) {
    var x = clamp(p, 0, 1);
    var u = 1 - x;
    return 1 - u * u * u;
  }

  function valueToY(v, zeroY) {
    return zeroY - (v / Y_MAX) * HALF_H;
  }

  function computeStats(arr) {
    var n = arr.length;
    if (!n) return { rms: 0, kurtosis: 0, peak: 0, crest: 0 };
    var sum = 0;
    var sumSq = 0;
    var peak = 0;
    for (var i = 0; i < n; i++) {
      var v = arr[i];
      sum += v;
      sumSq += v * v;
      var av = v < 0 ? -v : v;
      if (av > peak) peak = av;
    }
    var mean = sum / n;
    var m2 = 0;
    var m4 = 0;
    for (var j = 0; j < n; j++) {
      var d = arr[j] - mean;
      var d2 = d * d;
      m2 += d2;
      m4 += d2 * d2;
    }
    m2 /= n;
    m4 /= n;
    var rms = Math.sqrt(sumSq / n);
    var kurtosis = m2 > 0 ? m4 / (m2 * m2) : 0;
    var crest = rms > 0 ? peak / rms : 0;
    return { rms: rms, kurtosis: kurtosis, peak: peak, crest: crest };
  }

  function buildTrack(arr, zeroY) {
    var n = arr.length;
    var colYLow = new Float32Array(COLS_PER_REC);
    var colYHigh = new Float32Array(COLS_PER_REC);

    for (var c = 0; c < COLS_PER_REC; c++) {
      var s0 = Math.floor((c * n) / COLS_PER_REC);
      var s1 = Math.floor(((c + 1) * n) / COLS_PER_REC);
      if (s1 <= s0) s1 = s0 + 1;
      if (s1 > n) s1 = n;

      var vMin = arr[s0];
      var vMax = vMin;
      for (var i = s0 + 1; i < s1; i++) {
        var v = arr[i];
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
      colYLow[c] = valueToY(vMin, zeroY);
      colYHigh[c] = valueToY(vMax, zeroY);
    }

    var windows = new Array(NUM_CHUNKS);
    for (var w = 0; w < NUM_CHUNKS; w++) {
      var startCol = w * COLS_PER_CHUNK;
      var parts = [];
      var prevY = 0;

      for (var rel = -1; rel <= WINDOW_COLS; rel++) {
        var col = ((startCol + rel) % COLS_PER_REC + COLS_PER_REC) % COLS_PER_REC;
        var x = rel * COL_W + 1;
        var yA = colYLow[col];
        var yB = colYHigh[col];

        if (rel === -1) {
          parts.push('M' + x + ' ' + yA.toFixed(1));
          if (Math.abs(yB - yA) >= 0.1) {
            parts.push('L' + x + ' ' + yB.toFixed(1));
          }
          prevY = yB;
        } else {
          var first = Math.abs(yA - prevY) <= Math.abs(yB - prevY) ? yA : yB;
          var second = first === yA ? yB : yA;
          parts.push('L' + x + ' ' + first.toFixed(1));
          if (Math.abs(second - first) >= 0.1) {
            parts.push('L' + x + ' ' + second.toFixed(1));
          }
          prevY = second;
        }
      }
      windows[w] = parts.join('');
    }

    return {
      data: arr,
      n: n,
      pxPerSample: SCOPE_W / n,
      windows: windows
    };
  }

  function detectEarlyBursts(arr) {
    var n = arr.length;
    var list = [];
    for (var start = FIRST_BURST_SAMPLE; start < n; start += BURST_PERIOD_SAMPLES) {
      var end = Math.min(n, start + 40);
      var peakIdx = start;
      var peakVal = arr[start];
      var peakAbs = peakVal < 0 ? -peakVal : peakVal;
      for (var i = start + 1; i < end; i++) {
        var v = arr[i];
        var av = v < 0 ? -v : v;
        if (av > peakAbs) {
          peakAbs = av;
          peakVal = v;
          peakIdx = i;
        }
      }
      list.push({ start: start, peakIdx: peakIdx, peakVal: peakVal });
    }
    return list;
  }

  function buildBurstWindows(bursts, n) {
    var winSpanPx = WINDOW_CHUNKS * CHUNK_PX;
    var windows = new Array(NUM_CHUNKS);
    for (var w = 0; w < NUM_CHUNKS; w++) {
      var startPx = w * CHUNK_PX;
      var parts = [];
      for (var wrap = -1; wrap <= 2; wrap++) {
        for (var i = 0; i < bursts.length; i++) {
          var bx = (bursts[i].start / n) * SCOPE_W + wrap * SCOPE_W - startPx;
          if (bx >= -4 && bx <= winSpanPx + 4) {
            parts.push('M' + bx.toFixed(1) + ' 306V313');
          }
        }
      }
      windows[w] = parts.join('');
    }
    return windows;
  }

  function samplePeakInBackWindow(arr, headIdx, backCount) {
    var n = arr.length;
    var best = 0;
    var bestAbs = -1;
    for (var k = 0; k <= backCount; k++) {
      var idx = ((headIdx - k) % n + n) % n;
      var v = arr[idx];
      var av = v < 0 ? -v : v;
      if (av > bestAbs) {
        bestAbs = av;
        best = v;
      }
    }
    return best;
  }

  function formatRms(v) {
    return v.toFixed(2);
  }

  function formatK(v) {
    return v >= 5 ? v.toFixed(1) : v.toFixed(2);
  }

  function formatCf(v) {
    return v.toFixed(1);
  }

  function setTextCached(el, key, text) {
    if (cache[key] !== text) {
      el.textContent = text;
      cache[key] = text;
    }
  }

  function setAttrCached(el, key, attr, value) {
    var s = String(value);
    if (cache[key] !== s) {
      el.setAttribute(attr, s);
      cache[key] = s;
    }
  }

  function createSvgEl(tag, attrs) {
    var el = document.createElementNS(SVG_NS, tag);
    for (var name in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, name)) {
        el.setAttribute(name, String(attrs[name]));
      }
    }
    createdNodes.push(el);
    return el;
  }

  function clearCreated() {
    for (var i = 0; i < createdNodes.length; i++) {
      var node = createdNodes[i];
      if (node && node.parentNode) {
        node.parentNode.removeChild(node);
      }
    }
    createdNodes = [];
  }

  function q(root, suffix) {
    return root.querySelector('#' + SLIDE_ID + '-' + suffix);
  }

  function updateMetrics(prefix, stats, active, zeroY, reveal, showText, barOpacityMul, guideStrokeW, barStrokeW) {
    var barEl = refs[prefix + 'RmsBar'];
    var bandEl = refs[prefix + 'RmsBand'];
    var linePosEl = refs[prefix + 'RmsLinePos'];
    var lineNegEl = refs[prefix + 'RmsLineNeg'];
    var guideEl = refs[prefix + 'RmsGuide'];
    var rmsTxtEl = refs[prefix + 'RmsVal'];
    var kTxtEl = refs[prefix + 'KVal'];
    var cfTxtEl = refs[prefix + 'CfVal'];

    var rms = active && stats ? stats.rms * reveal : 0;
    var barH = (rms / Y_MAX) * HALF_H;
    var columnH = rms * RMS_COLUMN_SCALE;
    var columnY = zeroY - columnH;
    var barY = zeroY - barH;
    var negY = zeroY + barH;
    var bandH = barH * 2;
    var vis = (barH >= 0.2) ? barOpacityMul : 0;

    setAttrCached(barEl, prefix + 'BarY', 'y', columnY.toFixed(2));
    setAttrCached(barEl, prefix + 'BarH', 'height', columnH.toFixed(2));
    setAttrCached(barEl, prefix + 'BarOp', 'opacity', vis.toFixed(2));
    setAttrCached(barEl, prefix + 'BarSW', 'stroke-width', barStrokeW.toFixed(2));

    setAttrCached(bandEl, prefix + 'BandY', 'y', barY.toFixed(2));
    setAttrCached(bandEl, prefix + 'BandH', 'height', bandH.toFixed(2));

    setAttrCached(linePosEl, prefix + 'PosY1', 'y1', barY.toFixed(2));
    setAttrCached(linePosEl, prefix + 'PosY2', 'y2', barY.toFixed(2));
    setAttrCached(linePosEl, prefix + 'PosOp', 'opacity', vis.toFixed(2));

    setAttrCached(lineNegEl, prefix + 'NegY1', 'y1', negY.toFixed(2));
    setAttrCached(lineNegEl, prefix + 'NegY2', 'y2', negY.toFixed(2));
    setAttrCached(lineNegEl, prefix + 'NegOp', 'opacity', (vis * (prefix === 'late' ? 0.65 : 1)).toFixed(2));

    setAttrCached(guideEl, prefix + 'GuideY1', 'y1', barY.toFixed(2));
    setAttrCached(guideEl, prefix + 'GuideY2', 'y2', columnY.toFixed(2));
    setAttrCached(guideEl, prefix + 'GuideOp', 'opacity', vis.toFixed(2));
    setAttrCached(guideEl, prefix + 'GuideSW', 'stroke-width', guideStrokeW.toFixed(2));

    if (active && stats && showText) {
      setTextCached(rmsTxtEl, prefix + 'RmsTxt', formatRms(stats.rms));
      setTextCached(kTxtEl, prefix + 'KTxt', 'K ' + formatK(stats.kurtosis));
      setTextCached(cfTxtEl, prefix + 'CfTxt', 'CF ' + formatCf(stats.crest));
    } else {
      setTextCached(rmsTxtEl, prefix + 'RmsTxt', '–');
      setTextCached(kTxtEl, prefix + 'KTxt', '–');
      setTextCached(cfTxtEl, prefix + 'CfTxt', '–');
    }
  }

  Scene.register(SLIDE_ID, {
    setup: function (api) {
      clearCreated();
      cache = {};
      currentStep = 1;
      fallbackStepStart = 0;
      lastT = 0;

      var root = api.slide;
      refs = {
        earlyLane: q(root, 'early-lane'),
        earlyCable: q(root, 'early-cable'),
        earlyNotch: q(root, 'early-notch'),
        earlyCage: q(root, 'early-cage'),
        earlyShaft: q(root, 'early-shaft'),
        earlyImpact: q(root, 'early-impact'),
        earlyRmsBand: q(root, 'early-rms-band'),
        earlyRmsLinePos: q(root, 'early-rms-line-pos'),
        earlyRmsLineNeg: q(root, 'early-rms-line-neg'),
        earlyBurstMarkers: q(root, 'early-burst-markers'),
        earlyTrace: q(root, 'early-trace'),
        earlyPen: q(root, 'early-pen'),
        earlyRmsGuide: q(root, 'early-rms-guide'),
        earlyRmsBar: q(root, 'early-rms-bar'),
        earlyRmsVal: q(root, 'early-rms-val'),
        earlyKVal: q(root, 'early-k-val'),
        earlyCfVal: q(root, 'early-cf-val'),

        lateLane: q(root, 'late-lane'),
        lateMechanism: q(root, 'late-mechanism'),
        lateCable: q(root, 'late-cable'),
        lateRoughTrack: q(root, 'late-rough-track'),
        lateCage: q(root, 'late-cage'),
        lateShaft: q(root, 'late-shaft'),
        lateImpact: q(root, 'late-impact'),
        lateRmsBand: q(root, 'late-rms-band'),
        lateRmsLinePos: q(root, 'late-rms-line-pos'),
        lateRmsLineNeg: q(root, 'late-rms-line-neg'),
        lateTrace: q(root, 'late-trace'),
        latePen: q(root, 'late-pen'),
        lateRmsGuide: q(root, 'late-rms-guide'),
        lateRmsBar: q(root, 'late-rms-bar'),
        lateRmsVal: q(root, 'late-rms-val'),
        lateKVal: q(root, 'late-k-val'),
        lateCfVal: q(root, 'late-cf-val')
      };

      refs.lateImpactLines = Array.prototype.slice.call(refs.lateImpact.querySelectorAll('line'));
      lateChatterAngles = refs.lateImpactLines.map(function (ln) {
        var x1 = parseFloat(ln.getAttribute('x1')) || 0;
        var y1 = parseFloat(ln.getAttribute('y1')) || 0;
        return Math.atan2(y1, x1) * (180 / Math.PI);
      });

      refs.burstTicksPath = createSvgEl('path', {
        id: SLIDE_ID + '-burst-ticks',
        d: '',
        fill: 'none',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2',
        'stroke-linecap': 'round'
      });
      refs.earlyBurstMarkers.appendChild(refs.burstTicksPath);

      refs.activeArrivalLine = createSvgEl('line', {
        id: SLIDE_ID + '-arrival-line',
        x1: String(SCOPE_X1),
        y1: '306',
        x2: String(SCOPE_X1),
        y2: '422',
        stroke: 'var(--sk-accent)',
        'stroke-width': '2.4',
        'stroke-dasharray': '5 5',
        opacity: '0'
      });
      refs.earlyBurstMarkers.appendChild(refs.activeArrivalLine);

      refs.activeArrivalDot = createSvgEl('circle', {
        id: SLIDE_ID + '-arrival-dot',
        cx: String(SCOPE_X1),
        cy: String(EARLY_Y_ZERO),
        r: '5',
        fill: 'var(--sk-accent-soft)',
        stroke: 'var(--sk-accent)',
        'stroke-width': '2.5',
        opacity: '0'
      });
      refs.earlyBurstMarkers.appendChild(refs.activeArrivalDot);

      refs.earlyCablePulse = createSvgEl('circle', {
        id: SLIDE_ID + '-early-cable-pulse',
        cx: String(CABLE_X0),
        cy: String(EARLY_CABLE_Y),
        r: '4.5',
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '1.8',
        opacity: '0'
      });
      if (refs.earlyCable.nextSibling) {
        refs.earlyLane.insertBefore(refs.earlyCablePulse, refs.earlyCable.nextSibling);
      } else {
        refs.earlyLane.appendChild(refs.earlyCablePulse);
      }

      refs.lateCablePulses = [];
      for (var p = 0; p < 3; p++) {
        var dot = createSvgEl('circle', {
          id: SLIDE_ID + '-late-cable-pulse-' + p,
          cx: String(CABLE_X0),
          cy: String(LATE_CABLE_Y),
          r: '3.8',
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '1.5',
          opacity: '0'
        });
        if (refs.lateCable.nextSibling) {
          refs.lateMechanism.insertBefore(dot, refs.lateCable.nextSibling);
        } else {
          refs.lateMechanism.appendChild(dot);
        }
        refs.lateCablePulses.push(dot);
      }

      hasEarly = typeof Signals !== 'undefined' && Signals && Signals.early && Signals.early.length > 0;
      hasLate = typeof Signals !== 'undefined' && Signals && Signals.late && Signals.late.length > 0;

      if (hasEarly) {
        earlyTrack = buildTrack(Signals.early, EARLY_Y_ZERO);
        earlyStats = computeStats(Signals.early);
        earlyBursts = detectEarlyBursts(Signals.early);
        earlyBurstWindows = buildBurstWindows(earlyBursts, earlyTrack.n);
      } else {
        earlyTrack = null;
        earlyStats = null;
        earlyBursts = [];
        earlyBurstWindows = [];
      }

      if (hasLate) {
        lateTrack = buildTrack(Signals.late, LATE_Y_ZERO);
        lateStats = computeStats(Signals.late);
      } else {
        lateTrack = null;
        lateStats = null;
      }

      refs.earlyTrace.setAttribute('d', hasEarly ? earlyTrack.windows[0] : '');
      refs.burstTicksPath.setAttribute('d', hasEarly ? earlyBurstWindows[0] : '');
      refs.lateTrace.setAttribute('d', hasLate ? lateTrack.windows[0] : '');
      cache.earlyChunk = hasEarly ? 0 : -1;
      cache.lateChunk = hasLate ? 0 : -1;
    },

    step: function (n, api) {
      var clamped = n < 1 ? 1 : (n > 3 ? 3 : n);
      currentStep = clamped;
      fallbackStepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : lastT;
    },

    draw: function (api, t) {
      if (!refs) return;
      lastT = t;

      var stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : fallbackStepStart;
      var elapsed = Math.max(0, t - stepStart);

      var passProgress = INITIAL_PASS_OFFSET + t / BALL_PASS_PERIOD;
      var passIdx = Math.floor(passProgress);
      var frac = passProgress - passIdx;

      var cageDeg = passProgress * BALL_SPACING_DEG;
      var shaftDeg = cageDeg / CAGE_RATIO;
      var cageRot = 'rotate(' + (cageDeg % 360).toFixed(2) + ')';
      var shaftRot = 'rotate(' + (shaftDeg % 360).toFixed(2) + ')';

      refs.earlyCage.setAttribute('transform', cageRot);
      refs.earlyShaft.setAttribute('transform', shaftRot);
      refs.lateCage.setAttribute('transform', cageRot);
      refs.lateShaft.setAttribute('transform', shaftRot);

      var headCont = FIRST_BURST_SAMPLE + passProgress * BURST_PERIOD_SAMPLES;

      var earlyReveal = 1;
      var earlyShowText = true;
      var lateLaneOp = 0.26;
      var lateTrackOp = 0;
      var lateRoughOp = 0.35;
      var lateReveal = 0;
      var lateShowText = false;
      var earlyImpactScaleMul = 1;
      var earlyGuideW = 2.2;
      var lateGuideW = 2.2;
      var earlyBarW = 2.5;
      var lateBarW = 2.5;

      if (currentStep === 1) {
        earlyReveal = easeOutCubic((elapsed - 0.05) / 0.75);
        earlyShowText = elapsed >= 0.45;
        lateLaneOp = 0.26;
        lateTrackOp = 0;
        lateRoughOp = 0.35;
        lateReveal = 0;
        lateShowText = false;
        earlyImpactScaleMul = 1;
      } else if (currentStep === 2) {
        earlyReveal = 1;
        earlyShowText = true;
        var lateFade = easeOutCubic(elapsed / 0.42);
        lateLaneOp = 0.26 + 0.74 * lateFade;
        lateTrackOp = lateFade;
        lateRoughOp = 0.35 + 0.65 * lateFade;
        lateReveal = easeOutCubic((elapsed - 0.1) / 0.75);
        lateShowText = elapsed >= 0.5;
        earlyImpactScaleMul = 0.55;
      } else {
        earlyReveal = 1;
        earlyShowText = true;
        lateLaneOp = 1;
        lateTrackOp = 1;
        lateRoughOp = 1;
        lateReveal = 1;
        lateShowText = true;
        earlyImpactScaleMul = 0.9;

        var cmpPhase = elapsed % 8;
        if (cmpPhase < 3) {
          var ePulse = Math.sin((cmpPhase / 3) * Math.PI);
          earlyBarW = 2.5 + 1.2 * ePulse;
          earlyGuideW = 2.2 + 1.2 * ePulse;
        } else if (cmpPhase < 6) {
          var lPulse = Math.sin(((cmpPhase - 3) / 3) * Math.PI);
          lateBarW = 2.5 + 1.2 * lPulse;
          lateGuideW = 2.2 + 1.2 * lPulse;
        }
      }

      setAttrCached(refs.lateLane, 'lateLaneOp', 'opacity', lateLaneOp.toFixed(3));
      setAttrCached(refs.lateMechanism, 'lateMechanismOp', 'opacity', lateTrackOp.toFixed(3));
      setAttrCached(refs.lateRoughTrack, 'lateRoughOp', 'opacity', lateRoughOp.toFixed(3));
      setAttrCached(refs.lateTrace, 'lateTraceOp', 'opacity', (hasLate ? lateTrackOp : 0).toFixed(3));
      setAttrCached(refs.latePen, 'latePenOp', 'opacity', (hasLate ? lateTrackOp : 0).toFixed(3));

      if (hasEarly && earlyTrack) {
        var eN = earlyTrack.n;
        var eLeftMod = ((headCont % eN) + eN) % eN;
        var eLeftPx = eLeftMod * earlyTrack.pxPerSample;
        var eChunk = Math.floor(eLeftPx / CHUNK_PX);
        if (eChunk >= NUM_CHUNKS) eChunk = NUM_CHUNKS - 1;
        var eLocalPx = eLeftPx - eChunk * CHUNK_PX;
        var eTx = SCOPE_X0 - eLocalPx;
        var eTransform = 'translate(' + eTx.toFixed(2) + ' 0)';

        if (cache.earlyChunk !== eChunk) {
          refs.earlyTrace.setAttribute('d', earlyTrack.windows[eChunk]);
          refs.burstTicksPath.setAttribute('d', earlyBurstWindows[eChunk]);
          cache.earlyChunk = eChunk;
        }
        refs.earlyTrace.setAttribute('transform', eTransform);
        refs.burstTicksPath.setAttribute('transform', eTransform);

        var eHeadIdx = ((Math.floor(headCont) % eN) + eN) % eN;
        var ePenVal = samplePeakInBackWindow(earlyTrack.data, eHeadIdx, 8);
        var ePenY = clamp(valueToY(ePenVal, EARLY_Y_ZERO), EARLY_Y_TOP + 4, EARLY_Y_BOT - 4);
        refs.earlyPen.setAttribute('cy', ePenY.toFixed(1));
        setAttrCached(refs.earlyPen, 'earlyPenOp', 'opacity', '1');
      } else {
        refs.earlyPen.setAttribute('opacity', '0');
      }

      if (frac < 0.35) {
        var ip = frac / 0.35;
        var impOp = (1 - ip) * (1 - ip) * earlyImpactScaleMul;
        var impScale = 0.72 + 0.58 * ip;
        refs.earlyImpact.setAttribute('opacity', impOp.toFixed(3));
        refs.earlyImpact.setAttribute('transform', 'translate(0 54) scale(' + impScale.toFixed(3) + ')');
        refs.earlyNotch.setAttribute('stroke-width', (3 + 2.2 * (1 - ip) * earlyImpactScaleMul).toFixed(2));
      } else {
        refs.earlyImpact.setAttribute('opacity', '0');
        refs.earlyNotch.setAttribute('stroke-width', '3');
      }

      if (frac < 0.16) {
        var cp = frac / 0.16;
        var pulseX = CABLE_X0 + cp * (CABLE_X1 - CABLE_X0);
        var pulseOp = (0.35 + 0.65 * Math.sin(cp * Math.PI)) * earlyImpactScaleMul;
        refs.earlyCablePulse.setAttribute('cx', pulseX.toFixed(1));
        refs.earlyCablePulse.setAttribute('opacity', pulseOp.toFixed(3));
      } else {
        refs.earlyCablePulse.setAttribute('opacity', '0');
      }

      if (hasEarly && earlyTrack && earlyBursts.length > 0 && frac < 0.68) {
        var ap = frac / 0.68;
        var arrivalX = SCOPE_X1 - frac * (BURST_PERIOD_SAMPLES * earlyTrack.pxPerSample);
        var lineOp = Math.pow(1 - ap, 1.4) * (currentStep === 1 ? 0.72 : (currentStep === 2 ? 0.32 : 0.58));
        refs.activeArrivalLine.setAttribute('x1', arrivalX.toFixed(1));
        refs.activeArrivalLine.setAttribute('x2', arrivalX.toFixed(1));
        refs.activeArrivalLine.setAttribute('opacity', lineOp.toFixed(3));

        var bIdx = ((passIdx % earlyBursts.length) + earlyBursts.length) % earlyBursts.length;
        var burst = earlyBursts[bIdx];
        var dotX = arrivalX + (burst.peakIdx - burst.start) * earlyTrack.pxPerSample;
        if (dotX >= SCOPE_X0 + 4 && dotX <= SCOPE_X1 - 2) {
          var dotY = clamp(valueToY(burst.peakVal, EARLY_Y_ZERO), EARLY_Y_TOP + 5, EARLY_Y_BOT - 5);
          var dotOp = Math.pow(1 - ap, 1.2) * (currentStep === 1 ? 0.95 : (currentStep === 2 ? 0.42 : 0.8));
          refs.activeArrivalDot.setAttribute('cx', dotX.toFixed(1));
          refs.activeArrivalDot.setAttribute('cy', dotY.toFixed(1));
          refs.activeArrivalDot.setAttribute('opacity', dotOp.toFixed(3));
        } else {
          refs.activeArrivalDot.setAttribute('opacity', '0');
        }
      } else {
        refs.activeArrivalLine.setAttribute('opacity', '0');
        refs.activeArrivalDot.setAttribute('opacity', '0');
      }

      var lateAmpNorm = 0.5 + 0.5 * Math.sin(t * 17.3);
      if (hasLate && lateTrack) {
        var lN = lateTrack.n;
        var lLeftMod = ((headCont % lN) + lN) % lN;
        var lLeftPx = lLeftMod * lateTrack.pxPerSample;
        var lChunk = Math.floor(lLeftPx / CHUNK_PX);
        if (lChunk >= NUM_CHUNKS) lChunk = NUM_CHUNKS - 1;
        var lLocalPx = lLeftPx - lChunk * CHUNK_PX;
        var lTx = SCOPE_X0 - lLocalPx;

        if (cache.lateChunk !== lChunk) {
          refs.lateTrace.setAttribute('d', lateTrack.windows[lChunk]);
          cache.lateChunk = lChunk;
        }
        refs.lateTrace.setAttribute('transform', 'translate(' + lTx.toFixed(2) + ' 0)');

        var lHeadIdx = ((Math.floor(headCont) % lN) + lN) % lN;
        var lPenVal = samplePeakInBackWindow(lateTrack.data, lHeadIdx, 3);
        var lPenY = clamp(valueToY(lPenVal, LATE_Y_ZERO), LATE_Y_TOP + 4, LATE_Y_BOT - 4);
        refs.latePen.setAttribute('cy', lPenY.toFixed(1));
        lateAmpNorm = clamp((lPenVal < 0 ? -lPenVal : lPenVal) / 14, 0.25, 1);
      }

      if (lateTrackOp > 0.01) {
        for (var j = 0; j < refs.lateImpactLines.length; j++) {
          var theta = lateChatterAngles[j];
          var relDeg = ((theta - cageDeg) % BALL_SPACING_DEG + BALL_SPACING_DEG) % BALL_SPACING_DEG;
          var dist = relDeg > BALL_SPACING_DEG * 0.5 ? BALL_SPACING_DEG - relDeg : relDeg;
          var prox = Math.max(0, 1 - dist / 16);
          var flutter = 0.55 + 0.45 * Math.sin(t * 24 + j * 1.9);
          var chatterOp = lateTrackOp * Math.min(1, 0.16 + 0.84 * prox * (0.45 * flutter + 0.55 * lateAmpNorm));
          refs.lateImpactLines[j].setAttribute('opacity', chatterOp.toFixed(3));
        }

        for (var p = 0; p < refs.lateCablePulses.length; p++) {
          var u = (t * 1.45 + p / refs.lateCablePulses.length) % 1;
          var lpx = CABLE_X0 + u * (CABLE_X1 - CABLE_X0);
          var lpo = lateTrackOp * Math.sin(u * Math.PI) * 0.9;
          refs.lateCablePulses[p].setAttribute('cx', lpx.toFixed(1));
          refs.lateCablePulses[p].setAttribute('opacity', lpo.toFixed(3));
        }
      } else {
        for (var j2 = 0; j2 < refs.lateImpactLines.length; j2++) {
          refs.lateImpactLines[j2].setAttribute('opacity', '0');
        }
        for (var p2 = 0; p2 < refs.lateCablePulses.length; p2++) {
          refs.lateCablePulses[p2].setAttribute('opacity', '0');
        }
      }

      updateMetrics('early', earlyStats, hasEarly, EARLY_Y_ZERO, earlyReveal, earlyShowText, 1, earlyGuideW, earlyBarW);
      updateMetrics('late', lateStats, hasLate && currentStep >= 2, LATE_Y_ZERO, lateReveal, lateShowText, lateTrackOp, lateGuideW, lateBarW);
    },

    dispose: function () {
      clearCreated();
      refs = null;
      earlyTrack = null;
      lateTrack = null;
      earlyStats = null;
      lateStats = null;
      earlyBursts = [];
      earlyBurstWindows = [];
      lateChatterAngles = [];
      cache = {};
    }
  });
})();
