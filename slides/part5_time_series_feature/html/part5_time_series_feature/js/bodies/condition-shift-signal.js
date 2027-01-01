(function () {
  'use strict';

  var NS = 'http://www.w3.org/2000/svg';
  var ID = 'condition-shift-signal';

  // Plot geometry (matches scene.svg.js)
  var PLOT_X0 = 186;
  var PLOT_X1 = 740;
  var ZERO_Y = 524;
  var PX_PER_UNIT = 44; // ±4 m/s² maps to y = 348..700
  var UPPER_PEG_Y = 323;
  var LOWER_PEG_Y = 709;
  var BRACKET_Y = 704;

  // Cycle timings (seconds)
  var BEAT_DT = 0.40;
  var STEP1_CYCLE = 8.4; // 3.2s stream + 4.2s hold + 1.0s reset
  var STEP2_FIRST_MORPH = 1.4;
  var STEP2_FIRST_HOLD = 4.0;
  var STEP2_FIRST_RESET = 1.0;
  var STEP2_FIRST_LEN = STEP2_FIRST_MORPH + STEP2_FIRST_HOLD + STEP2_FIRST_RESET; // 6.4s
  var STEP2_BEAT = 0.30; // 2.4s stream
  var STEP2_CYCLE = 8.8; // 2.4s stream + 1.4s morph + 4.0s hold + 1.0s reset
  var STEP3_CYCLE = 8.4; // 3.2s stream + 4.2s hold + 1.0s reset

  var state = null;

  function el(tag, attrs) {
    var node = document.createElementNS(NS, tag);
    if (attrs) {
      for (var k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
    }
    return node;
  }

  function clearGroup(g) {
    if (!g) return;
    while (g.firstChild) g.removeChild(g.firstChild);
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function easeOutCubic(t) {
    var u = 1 - clamp01(t);
    return 1 - u * u * u;
  }

  function smoothstep(t) {
    var u = clamp01(t);
    return u * u * (3 - 2 * u);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function computeStats(arr) {
    var n = arr.length;
    var sum = 0;
    var i;
    for (i = 0; i < n; i++) sum += arr[i];
    var mean = sum / n;

    var sumSq = 0;
    var sumC2 = 0;
    var sumC4 = 0;
    var peak = 0;
    for (i = 0; i < n; i++) {
      var v = arr[i];
      var av = Math.abs(v);
      if (av > peak) peak = av;
      sumSq += v * v;
      var c = v - mean;
      var c2 = c * c;
      sumC2 += c2;
      sumC4 += c2 * c2;
    }
    var rms = Math.sqrt(sumSq / n);
    var variance = sumC2 / n;
    var kurtosis = variance > 0 ? (sumC4 / n) / (variance * variance) : 0;
    var cf = rms > 0 ? peak / rms : 0;
    return { rms: rms, kurtosis: kurtosis, cf: cf, peak: peak };
  }

  function setTextIfChanged(node, text) {
    if (node && node.textContent !== text) {
      node.textContent = text;
    }
  }

  function setAttrIfChanged(node, attr, val) {
    if (!node) return;
    var s = String(val);
    if (node.getAttribute(attr) !== s) {
      node.setAttribute(attr, s);
    }
  }

  function fmt(num) {
    return num.toFixed(2);
  }

  Scene.register(ID, {
    setup: function (api) {
      state = null;
      if (typeof Signals === 'undefined' || !Signals || !Array.isArray(Signals.D) || Signals.D.length === 0) {
        return;
      }

      var slide = api.slide;
      function q(suffix) {
        return slide.querySelector('#' + ID + '-' + suffix);
      }

      var dataD = Signals.D.slice();
      var n = dataD.length;
      var data2D = [];
      var i;
      for (i = 0; i < n; i++) data2D.push(dataD[i] * 2);

      var stats1 = computeStats(dataD);
      var stats2 = computeStats(data2D);

      var std1 = [];
      var std2 = [];
      for (i = 0; i < n; i++) {
        std1.push(stats1.rms > 0 ? dataD[i] / stats1.rms : 0);
        std2.push(stats2.rms > 0 ? data2D[i] / stats2.rms : 0);
      }

      // Single index->x and value->y mapping functions
      var stepX = n > 1 ? 66 : 0;
      var startX = (PLOT_X0 + PLOT_X1) * 0.5 - ((n - 1) * stepX) * 0.5;
      function xOf(idx) {
        return startX + idx * stepX;
      }
      function yOf(val) {
        return ZERO_Y - val * PX_PER_UNIT;
      }

      // Query static and empty container elements
      var gYTicks = q('y-ticks');
      var gXTicks = q('x-ticks');
      var gBracket = q('bracket');
      var gStrings = q('strings');
      var gStemsD = q('stems-d');
      var gStems2D = q('stems-2d');
      var gUpperPegs = q('upper-pegs');
      var gLowerPegs = q('lower-pegs');

      clearGroup(gYTicks);
      clearGroup(gXTicks);
      clearGroup(gBracket);
      clearGroup(gStrings);
      clearGroup(gStemsD);
      clearGroup(gStems2D);
      clearGroup(gUpperPegs);
      clearGroup(gLowerPegs);

      // Build Y-axis ticks (±4, ±2, 0)
      var yTickVals = [4, 2, 0, -2, -4];
      var unitNodes = [q('y-label')];   // hidden while the pattern without a unit is compared
      for (i = 0; i < yTickVals.length; i++) {
        var tv = yTickVals[i];
        var ty = yOf(tv);
        gYTicks.appendChild(el('line', {
          x1: PLOT_X0 - 10,
          y1: ty.toFixed(1),
          x2: PLOT_X0,
          y2: ty.toFixed(1),
          stroke: 'var(--sk-navy)',
          'stroke-width': '3.5',
          'stroke-linecap': 'round'
        }));
        var yTxt = el('text', {
          x: PLOT_X0 - 22,
          y: (ty + 14).toFixed(1),
          'text-anchor': 'end',
          'font-family': 'inherit',
          'font-size': '43',
          'font-weight': '650',
          fill: 'var(--sk-navy)'
        });
        yTxt.textContent = String(tv).replace('-', '−');
        if (tv !== 0) unitNodes.push(yTxt);
        gYTicks.appendChild(yTxt);
      }

      // Build X-axis ticks (1..8) and spool pegs on upper & lower bars
      var items = [];
      for (i = 0; i < n; i++) {
        var xi = xOf(i);

        // X tick mark & number
        gXTicks.appendChild(el('line', {
          x1: xi.toFixed(1),
          y1: '700',
          x2: xi.toFixed(1),
          y2: '709',
          stroke: 'var(--sk-navy)',
          'stroke-width': '3',
          'stroke-linecap': 'round'
        }));
        var xTxt = el('text', {
          x: xi.toFixed(1),
          y: '788',
          'text-anchor': 'middle',
          'font-family': 'inherit',
          'font-size': '43',
          'font-weight': '650',
          fill: 'var(--sk-navy)'
        });
        xTxt.textContent = String(i + 1);
        gXTicks.appendChild(xTxt);

        // Upper spool peg
        gUpperPegs.appendChild(el('rect', {
          x: (xi - 4).toFixed(1),
          y: '312',
          width: '8',
          height: '10',
          rx: '2',
          fill: 'var(--sk-blue-band)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2'
        }));
        gUpperPegs.appendChild(el('circle', {
          cx: xi.toFixed(1),
          cy: String(UPPER_PEG_Y),
          r: '4',
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2'
        }));

        // Lower spool peg
        gLowerPegs.appendChild(el('rect', {
          x: (xi - 4).toFixed(1),
          y: '710',
          width: '8',
          height: '10',
          rx: '2',
          fill: 'var(--sk-blue-band)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2'
        }));
        gLowerPegs.appendChild(el('circle', {
          cx: xi.toFixed(1),
          cy: String(LOWER_PEG_Y),
          r: '4',
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2'
        }));

        // Marionette string (from upper peg for positive values, lower peg for negative)
        var isPos = dataD[i] >= 0;
        var stringLine = el('line', {
          x1: xi.toFixed(1),
          y1: String(isPos ? UPPER_PEG_Y : LOWER_PEG_Y),
          x2: xi.toFixed(1),
          y2: String(ZERO_Y),
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.2',
          'stroke-dasharray': '5 4',
          'stroke-linecap': 'round',
          opacity: '0'
        });
        gStrings.appendChild(stringLine);

        // Base signal D stem & bead (outer blue ring so orange core centers cleanly when standardized)
        var stemD = el('line', {
          x1: xi.toFixed(1),
          y1: String(ZERO_Y),
          x2: xi.toFixed(1),
          y2: String(ZERO_Y),
          stroke: 'var(--sk-blue-mid)',
          'stroke-width': '8',
          'stroke-linecap': 'round'
        });
        var beadD = el('circle', {
          cx: xi.toFixed(1),
          cy: String(ZERO_Y),
          r: '12',
          fill: 'var(--sk-pale)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '3.5',
          opacity: '0'
        });
        gStemsD.appendChild(stemD);
        gStemsD.appendChild(beadD);

        // Scaled signal 2*D stem & puppet-bead
        var stem2D = el('line', {
          x1: xi.toFixed(1),
          y1: String(ZERO_Y),
          x2: xi.toFixed(1),
          y2: String(ZERO_Y),
          stroke: 'var(--sk-accent)',
          'stroke-width': '4.2',
          'stroke-linecap': 'round'
        });
        var bead2D = el('circle', {
          cx: xi.toFixed(1),
          cy: String(ZERO_Y),
          r: '8.5',
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-card)',
          'stroke-width': '2.5',
          opacity: '0'
        });
        gStems2D.appendChild(stem2D);
        gStems2D.appendChild(bead2D);

        items.push({
          x: xi,
          isPos: isPos,
          d: dataD[i],
          d2: data2D[i],
          z1: std1[i],
          z2: std2[i],
          stringLine: stringLine,
          stemD: stemD,
          beadD: beadD,
          stem2D: stem2D,
          bead2D: bead2D
        });
      }

      // Trailing eight-sample window bracket
      var bracketPath = el('path', {
        d: '',
        fill: 'none',
        stroke: 'var(--sk-blue-band)',
        'stroke-width': '3.5',
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
        opacity: '0'
      });
      var bracketPip = el('circle', {
        cx: xOf(0).toFixed(1),
        cy: String(BRACKET_Y),
        r: '5',
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-card)',
        'stroke-width': '2',
        opacity: '0'
      });
      gBracket.appendChild(bracketPath);
      gBracket.appendChild(bracketPip);

      // Position RMS guides from calculated values
      var rms1Pos = q('rms1-pos');
      var rms1Neg = q('rms1-neg');
      var rms1Dot = q('rms1-dot');
      var rms2Pos = q('rms2-pos');
      var rms2Neg = q('rms2-neg');
      var rms2Dot = q('rms2-dot');

      var yRms1Pos = yOf(stats1.rms);
      var yRms1Neg = yOf(-stats1.rms);
      var yRms2Pos = yOf(stats2.rms);
      var yRms2Neg = yOf(-stats2.rms);

      setAttrIfChanged(rms1Pos, 'y1', yRms1Pos.toFixed(1));
      setAttrIfChanged(rms1Pos, 'y2', yRms1Pos.toFixed(1));
      setAttrIfChanged(rms1Neg, 'y1', yRms1Neg.toFixed(1));
      setAttrIfChanged(rms1Neg, 'y2', yRms1Neg.toFixed(1));
      setAttrIfChanged(rms1Dot, 'cy', yRms1Pos.toFixed(1));

      setAttrIfChanged(rms2Pos, 'y1', yRms2Pos.toFixed(1));
      setAttrIfChanged(rms2Pos, 'y2', yRms2Pos.toFixed(1));
      setAttrIfChanged(rms2Neg, 'y1', yRms2Neg.toFixed(1));
      setAttrIfChanged(rms2Neg, 'y2', yRms2Neg.toFixed(1));
      setAttrIfChanged(rms2Dot, 'cy', yRms2Pos.toFixed(1));

      state = {
        step: 1,
        n: n,
        items: items,
        stats1: stats1,
        stats2: stats2,
        xOf: xOf,
        yOf: yOf,
        unitNodes: unitNodes,
        upperBar: q('upper-bar'),
        lowerBar: q('lower-bar'),
        rms1Pos: rms1Pos,
        rms1Neg: rms1Neg,
        rms1Dot: rms1Dot,
        rms2Pos: rms2Pos,
        rms2Neg: rms2Neg,
        rms2Dot: rms2Dot,
        bracketPath: bracketPath,
        bracketPip: bracketPip,
        sameBadge: q('same-badge'),
        rms1Val: q('rms1-val'),
        rms2Val: q('rms2-val'),
        kVal: q('k-val'),
        cfVal: q('cf-val'),
        strRms1: fmt(stats1.rms),
        strRms2: fmt(stats2.rms),
        strK: 'K ' + fmt(stats1.kurtosis),
        strCf: 'CF ' + fmt(stats1.cf)
      };
    },

    step: function (n) {
      if (!state) return;
      state.step = n < 1 ? 1 : n > 3 ? 3 : n;
    },

    draw: function (api, t) {
      if (!state) return;

      var s = state;
      var n = s.n;
      var step = s.step;
      var stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      var localT = Math.max(0, t - stepStarted);

      // Animation parameters to resolve for this frame
      var streamBeat = BEAT_DT;
      var streamEnd = n * streamBeat;
      var phaseT = 0;
      var stdMix = 0;       // 0 = raw D & 2*D, 1 = standardized D/RMS & 2D/RMS
      var resetFade = 1;    // 1 = full amplitude, 0 = eased back to zero at cycle end
      var windowComplete = false;
      var showShapeStats = false;
      var showRmsStats = false;
      var cycleT = 0;

      if (step === 1) {
        cycleT = localT % STEP1_CYCLE;
        phaseT = cycleT;
        if (cycleT >= streamEnd && cycleT < STEP1_CYCLE - 1.0) {
          windowComplete = true;
          showRmsStats = true;
        } else if (cycleT >= STEP1_CYCLE - 1.0) {
          windowComplete = true;
          showRmsStats = true;
          resetFade = 1 - smoothstep((cycleT - (STEP1_CYCLE - 1.0)) / 1.0);
        }
      } else if (step === 2) {
        showShapeStats = true;
        showRmsStats = true;
        if (localT < STEP2_FIRST_LEN) {
          // Smooth entry into Step 2: start from full window and morph immediately to standardized
          phaseT = n * STEP2_BEAT + 1.0;
          windowComplete = true;
          if (localT < STEP2_FIRST_MORPH) {
            stdMix = smoothstep(localT / STEP2_FIRST_MORPH);
          } else if (localT < STEP2_FIRST_MORPH + STEP2_FIRST_HOLD) {
            stdMix = 1;
          } else {
            var rU = smoothstep((localT - (STEP2_FIRST_MORPH + STEP2_FIRST_HOLD)) / STEP2_FIRST_RESET);
            stdMix = 1 - rU * 0.4;
            resetFade = 1 - rU;
          }
        } else {
          streamBeat = STEP2_BEAT;
          streamEnd = n * streamBeat;
          cycleT = (localT - STEP2_FIRST_LEN) % STEP2_CYCLE;
          phaseT = cycleT;
          var morphEnd = streamEnd + 1.4;
          var holdEnd = morphEnd + 4.0;
          if (cycleT >= streamEnd) {
            windowComplete = true;
          }
          if (cycleT >= streamEnd && cycleT < morphEnd) {
            stdMix = smoothstep((cycleT - streamEnd) / 1.4);
          } else if (cycleT >= morphEnd && cycleT < holdEnd) {
            stdMix = 1;
          } else if (cycleT >= holdEnd) {
            var rU2 = smoothstep((cycleT - holdEnd) / 1.0);
            stdMix = 1 - rU2 * 0.4;
            resetFade = 1 - rU2;
          }
        }
      } else {
        // Step 3: full paired replay with unchanged timing and all results visible
        cycleT = localT % STEP3_CYCLE;
        phaseT = cycleT;
        if (cycleT >= streamEnd && cycleT < STEP3_CYCLE - 1.0) {
          windowComplete = true;
          showRmsStats = true;
          showShapeStats = true;
        } else if (cycleT >= STEP3_CYCLE - 1.0) {
          windowComplete = true;
          showRmsStats = true;
          showShapeStats = true;
          resetFade = 1 - smoothstep((cycleT - (STEP3_CYCLE - 1.0)) / 1.0);
        }
      }

      // Compute per-sample arrival progress and living tension motion
      var arrivedCount = 0;
      var newestIdx = -1;
      var beatKick = 0;
      var sumSqD = 0;
      var sumSq2D = 0;
      var weightSum = 0;

      // Gentle continuous breathing on the marionette bars so motion never freezes
      var breathe = Math.sin(t * 2.1) * 1.6;
      // Traveling timing pulse across indices during hold
      var scanPos = ((t * 1.6) % (n + 1.5)) - 0.5;

      var i;
      var progs = [];
      for (i = 0; i < n; i++) {
        var bStart = i * streamBeat;
        var rawP = clamp01((phaseT - bStart) / 0.34);
        var p = easeOutCubic(rawP) * resetFade;
        progs.push(p);

        if (rawP > 0.01) {
          arrivedCount = i + 1;
          newestIdx = i;
        }
        // Small mechanical pull impulse as each new sample is lifted
        if (rawP > 0 && rawP < 1) {
          beatKick += Math.sin(rawP * Math.PI) * 2.2;
        }

        // Accumulate running weighted RMS while streaming
        var w = clamp01(rawP);
        if (w > 0) {
          sumSqD += s.items[i].d * s.items[i].d * w;
          sumSq2D += s.items[i].d2 * s.items[i].d2 * w;
          weightSum += w;
        }
      }

      // Marionette bar positions: pulled outward (-8 upper / +6 lower) when stretched to 2*D,
      // relaxed inward (+4 upper / 0 lower) when standardized to 1*RMS
      var pullStrength = clamp01(arrivedCount / n) * resetFade * (1 - stdMix);
      var upperTy = lerp(4, -8, pullStrength) - beatKick * (1 - stdMix) + breathe * (0.45 + 0.55 * (1 - stdMix));
      var lowerTy = lerp(0, 6, pullStrength) + beatKick * 0.75 * (1 - stdMix) - breathe * (0.35 + 0.45 * (1 - stdMix));

      setAttrIfChanged(s.upperBar, 'transform', 'translate(0 ' + upperTy.toFixed(2) + ')');
      setAttrIfChanged(s.lowerBar, 'transform', 'translate(0 ' + lowerTy.toFixed(2) + ')');

      // Update each stem, bead, and marionette string
      for (i = 0; i < n; i++) {
        var it = s.items[i];
        var p = progs[i];

        // Target values interpolate smoothly between raw (D, 2D) and standardized (D/RMS, 2D/RMS)
        var valD = lerp(it.d, it.z1, stdMix) * p;
        var val2D = lerp(it.d2, it.z2, stdMix) * p;

        var yD = s.yOf(valD);
        var y2D = s.yOf(val2D);

        // Subtle hold-phase highlight pulse traveling left-to-right across the 8 pairs
        var scanDist = Math.abs(i - scanPos);
        var pulse = windowComplete && resetFade > 0.85 ? Math.max(0, 1 - scanDist * 1.1) : 0;

        // Update base signal D stem & bead
        setAttrIfChanged(it.stemD, 'y2', yD.toFixed(1));
        setAttrIfChanged(it.beadD, 'cy', yD.toFixed(1));
        setAttrIfChanged(it.beadD, 'r', (11.5 + pulse * 1.8).toFixed(1));
        setAttrIfChanged(it.beadD, 'opacity', p > 0.02 ? Math.min(1, p * 2.5).toFixed(2) : '0');

        // Update scaled signal 2*D stem & puppet-bead
        setAttrIfChanged(it.stem2D, 'y2', y2D.toFixed(1));
        setAttrIfChanged(it.bead2D, 'cy', y2D.toFixed(1));
        setAttrIfChanged(it.bead2D, 'r', (lerp(8.5, 6.5, stdMix) + pulse * 1.4).toFixed(1));
        setAttrIfChanged(it.bead2D, 'opacity', p > 0.02 ? Math.min(1, p * 2.5).toFixed(2) : '0');

        // Update marionette string from moving peg to puppet-bead
        var pegY = it.isPos ? (UPPER_PEG_Y + upperTy) : (LOWER_PEG_Y + lowerTy);
        setAttrIfChanged(it.stringLine, 'y1', pegY.toFixed(1));
        setAttrIfChanged(it.stringLine, 'y2', y2D.toFixed(1));
        var strOp = p > 0.02 ? (Math.min(1, p * 2) * lerp(0.68, 0.22, stdMix)) : 0;
        setAttrIfChanged(it.stringLine, 'opacity', strOp.toFixed(2));
      }

      // Update trailing eight-sample window bracket
      if (newestIdx >= 0 && resetFade > 0.05) {
        var bx0 = s.xOf(0) - 18;
        // Smoothly advance right edge of bracket to newest sample
        var fracRight = Math.min(n - 1, Math.max(0, (phaseT / streamBeat)));
        var bx1 = s.xOf(0) + fracRight * (n > 1 ? (s.xOf(1) - s.xOf(0)) : 0) + 18;
        var brOp = (resetFade * 0.92).toFixed(2);
        var dStr = 'M' + bx0.toFixed(1) + ' ' + (BRACKET_Y - 7) +
          ' V' + BRACKET_Y +
          ' H' + bx1.toFixed(1) +
          ' V' + (BRACKET_Y - 7);
        setAttrIfChanged(s.bracketPath, 'd', dStr);
        setAttrIfChanged(s.bracketPath, 'opacity', brOp);
        setAttrIfChanged(s.bracketPip, 'cx', (bx1 - 18).toFixed(1));
        setAttrIfChanged(s.bracketPip, 'opacity', brOp);
      } else {
        setAttrIfChanged(s.bracketPath, 'opacity', '0');
        setAttrIfChanged(s.bracketPip, 'opacity', '0');
      }

      // Update RMS guide lines (track running RMS during stream, then morph to ±1.00 during standardization)
      var liveRms1 = weightSum > 0.05 ? Math.sqrt(sumSqD / weightSum) : 0;
      var liveRms2 = weightSum > 0.05 ? Math.sqrt(sumSq2D / weightSum) : 0;
      var dispRms1 = lerp(liveRms1, 1.0, stdMix) * resetFade;
      var dispRms2 = lerp(liveRms2, 1.0, stdMix) * resetFade;

      var y1p = s.yOf(dispRms1);
      var y1n = s.yOf(-dispRms1);
      var y2p = s.yOf(dispRms2);
      var y2n = s.yOf(-dispRms2);

      setAttrIfChanged(s.rms1Pos, 'y1', y1p.toFixed(1));
      setAttrIfChanged(s.rms1Pos, 'y2', y1p.toFixed(1));
      setAttrIfChanged(s.rms1Neg, 'y1', y1n.toFixed(1));
      setAttrIfChanged(s.rms1Neg, 'y2', y1n.toFixed(1));
      setAttrIfChanged(s.rms1Dot, 'cy', y1p.toFixed(1));

      setAttrIfChanged(s.rms2Pos, 'y1', y2p.toFixed(1));
      setAttrIfChanged(s.rms2Pos, 'y2', y2p.toFixed(1));
      setAttrIfChanged(s.rms2Neg, 'y1', y2n.toFixed(1));
      setAttrIfChanged(s.rms2Neg, 'y2', y2n.toFixed(1));
      setAttrIfChanged(s.rms2Dot, 'cy', y2p.toFixed(1));

      // x / RMS has no unit: the m/s² axis and the RMS lines fade while the two patterns lie on each other
      var unitOp = (1 - smoothstep(stdMix / 0.6)).toFixed(2);
      for (i = 0; i < s.unitNodes.length; i++) setAttrIfChanged(s.unitNodes[i], 'opacity', unitOp);
      [s.rms1Pos, s.rms1Neg, s.rms1Dot, s.rms2Pos, s.rms2Neg, s.rms2Dot].forEach(function (g) { setAttrIfChanged(g, 'visibility', unitOp > 0.05 ? 'visible' : 'hidden'); });

      // "Same pattern" badge appears only when standardized overlap is reached in Step 2
      var badgeOp = step === 2 ? smoothstep((stdMix - 0.55) / 0.40) * resetFade : 0;
      setAttrIfChanged(s.sameBadge, 'opacity', badgeOp.toFixed(2));

      // Calculated readouts: show "–" until full 8-sample window is calculated
      if (step > 1 || showRmsStats || localT >= n * BEAT_DT) {
        setTextIfChanged(s.rms1Val, s.strRms1);
        setTextIfChanged(s.rms2Val, s.strRms2);
      } else {
        setTextIfChanged(s.rms1Val, '–');
        setTextIfChanged(s.rms2Val, '–');
      }

      var rmsReadoutOp = step === 2 ? lerp(1.0, 0.55, stdMix) : 1.0;
      setAttrIfChanged(s.rms1Val, 'opacity', rmsReadoutOp.toFixed(2));
      setAttrIfChanged(s.rms2Val, 'opacity', rmsReadoutOp.toFixed(2));

      if (step === 3 || (showShapeStats && localT >= 0.82)) {
        setTextIfChanged(s.kVal, s.strK);
        setTextIfChanged(s.cfVal, s.strCf);
      } else {
        setTextIfChanged(s.kVal, 'K –');
        setTextIfChanged(s.cfVal, 'CF –');
      }
    },

    dispose: function () {
      state = null;
    }
  });
})();
