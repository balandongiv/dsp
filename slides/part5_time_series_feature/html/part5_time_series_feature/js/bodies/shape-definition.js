(function () {
  var SVG_NS = 'http://www.w3.org/2000/svg';
  var SLIDE_ID = 'shape-definition';
  var EN_DASH = '\u2013';

  // Exact geometry aligned with scene.svg.js
  var ZERO_Y = 492;
  var PX_PER_UNIT = 42; // +4 -> 324, +2 -> 408, +1 -> 450, 0 -> 492, -4 -> 660
  var SLOT_W = 92;
  var X_RIGHT = 957; // 8 slots centered at x=635 (313..957 inside frame 220..1050)
  var PLOT_TOP_RAIL = 316;
  var PLOT_BOT_RAIL = 668;

  // Offsets aligning fraction blocks directly over gauge liquid columns
  var NUM_FROM_GAUGE_DX = -370; // 1126 - 1496
  var NUM_FROM_GAUGE_DY = 16;   // 408 - 392
  var DEN_FROM_GAUGE_DX = -190; // 1306 - 1496
  var DEN_FROM_GAUGE_DY = -58;  // 450 - 508

  // Replay droplet timing relative to a nonzero beat start (seconds)
  var PACKETS_PER_PULSE = 4;
  var RMS_LAUNCH_DELAY = 0.18;
  var RMS_STAGGER = 0.055;
  var RMS_FLIGHT_DUR = 0.40;
  var MAV_LAUNCH_DELAY = 0.20;
  var MAV_FLIGHT_DUR = 0.52;

  // Ambient flow cycle periods (distinct per source so streams move independently)
  var AMBIENT_PERIODS = [2.8, 2.4];

  // Runtime state (reset in setup/dispose)
  var ready = false;
  var currentStep = 0;
  var data = null;
  var refs = null;
  var attrCache = null;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function lerp(a, b, p) {
    return a + (b - a) * p;
  }

  function easeOutCubic(p) {
    var u = 1 - clamp(p, 0, 1);
    return 1 - u * u * u;
  }

  function easeInOutCubic(p) {
    var x = clamp(p, 0, 1);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  }

  function easeOutBackSoft(p) {
    var x = clamp(p, 0, 1);
    var c1 = 1.25;
    var c3 = c1 + 1;
    return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2);
  }

  function r1(n) {
    return Math.round(n * 10) / 10;
  }

  function r2(n) {
    return Math.round(n * 100) / 100;
  }

  function formatNum(v) {
    return v.toFixed(2);
  }

  function valToY(v) {
    return ZERO_Y - v * PX_PER_UNIT;
  }

  function slotToX(slotIdx, nSamples) {
    return X_RIGHT - (nSamples - 1 - slotIdx) * SLOT_W;
  }

  function svgEl(tag, attrs) {
    var el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (var k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, String(attrs[k]));
        }
      }
    }
    return el;
  }

  function setAttr(key, el, name, val) {
    if (!el) return;
    var s = String(val);
    var ck = key + '|' + name;
    if (attrCache[ck] === s) return;
    attrCache[ck] = s;
    el.setAttribute(name, s);
  }

  function setText(key, el, text) {
    if (!el) return;
    var s = String(text);
    var ck = key + '|text';
    if (attrCache[ck] === s) return;
    attrCache[ck] = s;
    el.textContent = s;
  }

  function buildPolyline(pts) {
    var segs = [];
    var total = 0;
    for (var i = 0; i < pts.length - 1; i++) {
      var dx = pts[i + 1][0] - pts[i][0];
      var dy = pts[i + 1][1] - pts[i][1];
      var len = Math.sqrt(dx * dx + dy * dy);
      segs.push({ x0: pts[i][0], y0: pts[i][1], dx: dx, dy: dy, len: len, start: total });
      total += len;
    }
    return { segs: segs, total: total };
  }

  function samplePolyline(poly, u) {
    var dist = clamp(u, 0, 1) * poly.total;
    var segs = poly.segs;
    for (var i = 0; i < segs.length; i++) {
      var s = segs[i];
      if (dist <= s.start + s.len || i === segs.length - 1) {
        var f = s.len > 0 ? (dist - s.start) / s.len : 0;
        return { x: s.x0 + s.dx * f, y: s.y0 + s.dy * f };
      }
    }
    return { x: segs[0].x0, y: segs[0].y0 };
  }

  function wavePath(x0, w, y, amp, phase) {
    var half = w * 0.5;
    var q1 = x0 + half * 0.5;
    var mid = x0 + half;
    var x1 = x0 + w;
    var dy = Math.sin(phase) * amp;
    return 'M' + x0 + ' ' + r1(y) +
      ' Q' + r1(q1) + ' ' + r1(y - dy) +
      ' ' + r1(mid) + ' ' + r1(y) +
      ' T' + r1(x1) + ' ' + r1(y);
  }

  function makeRmsPath(x, v) {
    return buildPolyline([
      [x, valToY(v)],
      [x, 472],
      [1050, 472],
      [1114, 472],
      [1114, 498],
      [1142, 498]
    ]);
  }

  function makeMavPath(x, v) {
    return buildPolyline([
      [x, valToY(v)],
      [x, 512],
      [1050, 512],
      [1278, 512],
      [1278, 502],
      [1322, 502]
    ]);
  }

  function buildDataAndParts(slide) {
    if (typeof Signals === 'undefined' || !Signals || !Array.isArray(Signals.B) || Signals.B.length === 0) {
      return null;
    }

    var B = Signals.B.slice();
    var N = B.length;
    var sumSq = 0;
    var sumAbs = 0;
    var nonzero = [];

    for (var i = 0; i < N; i++) {
      var v = B[i];
      sumSq += v * v;
      sumAbs += Math.abs(v);
      if (v !== 0) {
        nonzero.push({
          idx: i,
          val: v,
          sqContrib: (v * v) / N,
          absContrib: Math.abs(v) / N,
          restX: slotToX(i, N),
          entryX: slotToX(N - 1, N),
          ambientRmsPath: makeRmsPath(slotToX(i, N), v),
          ambientMavPath: makeMavPath(slotToX(i, N), v),
          replayRmsPath: makeRmsPath(slotToX(N - 1, N), v),
          replayMavPath: makeMavPath(slotToX(N - 1, N), v)
        });
      }
    }

    var fullRMS = Math.sqrt(sumSq / N);
    var fullMAV = sumAbs / N;
    var fullSF = fullMAV > 0 ? fullRMS / fullMAV : 0;

    var q = function (suffix) {
      return slide.querySelector('#' + SLIDE_ID + '-' + suffix);
    };

    var frameTicksG = q('frame-ticks');
    var stemsG = q('stems');
    var flowRmsG = q('flow-rms');
    var flowMavG = q('flow-mav');

    if (!frameTicksG || !stemsG || !flowRmsG || !flowMavG) {
      return null;
    }

    frameTicksG.replaceChildren();
    stemsG.replaceChildren();
    flowRmsG.replaceChildren();
    flowMavG.replaceChildren();

    // 1. Build 8-sample slot notches along rails and zero datum
    for (var s = 0; s < N; s++) {
      var sx = slotToX(s, N);
      frameTicksG.appendChild(svgEl('line', {
        x1: sx, y1: 330, x2: sx, y2: 654,
        stroke: 'var(--sk-pale-strong)',
        'stroke-width': 2
      }));
      frameTicksG.appendChild(svgEl('line', {
        x1: sx, y1: PLOT_TOP_RAIL, x2: sx, y2: PLOT_TOP_RAIL + 12,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 3,
        'stroke-linecap': 'round'
      }));
      frameTicksG.appendChild(svgEl('line', {
        x1: sx, y1: PLOT_BOT_RAIL - 12, x2: sx, y2: PLOT_BOT_RAIL,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 3,
        'stroke-linecap': 'round'
      }));
      frameTicksG.appendChild(svgEl('line', {
        x1: sx, y1: ZERO_Y - 7, x2: sx, y2: ZERO_Y + 7,
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round'
      }));
    }

    // 2. Build dynamic stem assemblies from Signals.B
    var stems = [];
    for (var k = 0; k < N; k++) {
      var val = B[k];
      var yEnd = valToY(val);
      var g = svgEl('g', {
        transform: 'translate(' + slotToX(k, N) + ' 0)',
        opacity: 1
      });

      var item = {
        idx: k,
        val: val,
        yEnd: yEnd,
        g: g,
        stemOuter: null,
        stemInner: null,
        pulse: null,
        dot: null,
        innerDot: null,
        badgeG: null
      };

      if (val !== 0) {
        item.stemOuter = svgEl('line', {
          x1: 0, y1: ZERO_Y, x2: 0, y2: yEnd,
          stroke: 'var(--sk-navy)',
          'stroke-width': 10,
          'stroke-linecap': 'round'
        });
        item.stemInner = svgEl('line', {
          x1: 0, y1: ZERO_Y, x2: 0, y2: yEnd,
          stroke: 'var(--sk-blue-mid)',
          'stroke-width': 4.5,
          'stroke-linecap': 'round'
        });
        item.pulse = svgEl('circle', {
          cx: 0, cy: yEnd, r: 14,
          fill: 'none',
          stroke: 'var(--sk-blue-mid)',
          'stroke-width': 3,
          opacity: 0
        });
        item.dot = svgEl('circle', {
          cx: 0, cy: yEnd, r: 11,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 4
        });
        item.innerDot = svgEl('circle', {
          cx: 0, cy: yEnd, r: 3.5,
          fill: 'var(--sk-pale)'
        });

        // White-plated sample value badge positioned clear of all guides & gridlines
        var isPos = val > 0;
        var labelY = isPos ? 378 : 632;
        var plateY = isPos ? 343 : 597;
        var plateW = isPos ? 62 : 56;
        var labelText = (isPos ? '+' : '−') + Math.abs(val);
        item.badgeG = svgEl('g', { opacity: 1 });
        item.badgeG.appendChild(svgEl('rect', {
          x: 20, y: plateY, width: plateW, height: 44, rx: 8,
          fill: 'var(--sk-card)',
          opacity: 0.94
        }));
        var txt = svgEl('text', {
          x: 28, y: labelY,
          'text-anchor': 'start',
          'font-family': 'inherit',
          'font-weight': '650',
          'font-size': '40',
          fill: 'var(--sk-navy)'
        });
        txt.textContent = labelText;
        item.badgeG.appendChild(txt);

        g.appendChild(item.stemOuter);
        g.appendChild(item.stemInner);
        g.appendChild(item.pulse);
        g.appendChild(item.dot);
        g.appendChild(item.innerDot);
        g.appendChild(item.badgeG);
      } else {
        item.dot = svgEl('circle', {
          cx: 0, cy: ZERO_Y, r: 8,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 4
        });
        g.appendChild(item.dot);
      }

      stemsG.appendChild(g);
      stems.push(item);
    }

    // 3. Build RMS packet pool (4 rounded squares per nonzero sample -> squared weight)
    var rmsPackets = [];
    for (var p = 0; p < nonzero.length * PACKETS_PER_PULSE; p++) {
      var rect = svgEl('rect', {
        x: -6.5, y: -6.5, width: 13, height: 13, rx: 3,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        opacity: 0
      });
      flowRmsG.appendChild(rect);
      rmsPackets.push(rect);
    }

    // 4. Build MAV droplet pool (1 round droplet per nonzero sample -> plain magnitude)
    var mavDroplets = [];
    for (var d = 0; d < nonzero.length; d++) {
      var circ = svgEl('circle', {
        cx: 0, cy: 0, r: 6.5,
        fill: 'var(--sk-pale-border)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        opacity: 0
      });
      flowMavG.appendChild(circ);
      mavDroplets.push(circ);
    }

    return {
      data: {
        B: B,
        N: N,
        sumSq: sumSq,
        sumAbs: sumAbs,
        fullRMS: fullRMS,
        fullMAV: fullMAV,
        fullSF: fullSF,
        fullRmsStr: formatNum(fullRMS),
        fullMavStr: formatNum(fullMAV),
        fullSfStr: formatNum(fullSF),
        nonzero: nonzero
      },
      refs: {
        frameTicksG: frameTicksG,
        stemsG: stemsG,
        flowRmsG: flowRmsG,
        flowMavG: flowMavG,
        stems: stems,
        rmsPackets: rmsPackets,
        mavDroplets: mavDroplets,
        guideRms: q('guide-rms'),
        guideMav: q('guide-mav'),
        rmsLiquid: q('rms-liquid'),
        rmsWave: q('rms-wave'),
        rmsVal: q('rms-val'),
        mavLiquid: q('mav-liquid'),
        mavWave: q('mav-wave'),
        mavVal: q('mav-val'),
        diffBracket: q('diff-bracket'),
        trackNum: q('track-num'),
        trackDen: q('track-den'),
        fracNum: q('frac-num'),
        fracNumWave: q('frac-num-wave'),
        fracDen: q('frac-den'),
        fracDenWave: q('frac-den-wave'),
        quotient: q('quotient')
      }
    };
  }

  function applyStemsFull(shiftX, stemOpacity) {
    var stems = refs.stems;
    var N = data.N;
    for (var i = 0; i < N; i++) {
      var st = stems[i];
      var sx = slotToX(i, N) + shiftX;
      setAttr('st' + i, st.g, 'transform', 'translate(' + r1(sx) + ' 0)');
      setAttr('st' + i, st.g, 'opacity', r2(stemOpacity));
      if (st.val !== 0) {
        setAttr('stO' + i, st.stemOuter, 'y2', st.yEnd);
        setAttr('stI' + i, st.stemInner, 'y2', st.yEnd);
        setAttr('stD' + i, st.dot, 'cy', st.yEnd);
        setAttr('stID' + i, st.innerDot, 'cy', st.yEnd);
        setAttr('stP' + i, st.pulse, 'cy', st.yEnd);
        setAttr('stB' + i, st.badgeG, 'opacity', 1);
      }
    }
  }

  function applyAmbientPulses(t, alpha) {
    var nz = data.nonzero;
    for (var j = 0; j < nz.length; j++) {
      var st = refs.stems[nz[j].idx];
      var period = AMBIENT_PERIODS[j % AMBIENT_PERIODS.length];
      var ph = (t % period) / period;
      if (alpha > 0.01 && ph < 0.48) {
        var u = ph / 0.48;
        setAttr('stP' + st.idx, st.pulse, 'r', r1(12 + u * 16));
        setAttr('stP' + st.idx, st.pulse, 'opacity', r2((1 - u) * 0.55 * alpha));
      } else {
        setAttr('stP' + st.idx, st.pulse, 'opacity', 0);
      }
    }
  }

  function applyAmbientDroplets(t, alpha) {
    var nz = data.nonzero;
    for (var j = 0; j < nz.length; j++) {
      var src = nz[j];
      var period = AMBIENT_PERIODS[j % AMBIENT_PERIODS.length];

      // 4 RMS rounded-square packets flow per 1 MAV round droplet
      for (var k = 0; k < PACKETS_PER_PULSE; k++) {
        var idx = j * PACKETS_PER_PULSE + k;
        var el = refs.rmsPackets[idx];
        var ph = ((t + k * (period / PACKETS_PER_PULSE)) % period) / period;
        if (alpha <= 0.01 || ph > 0.88) {
          setAttr('rp' + idx, el, 'opacity', 0);
        } else {
          var u = ph / 0.88;
          var pos = samplePolyline(src.ambientRmsPath, u);
          var fade = u < 0.08 ? u / 0.08 : (u > 0.90 ? (1 - u) / 0.10 : 1);
          setAttr('rp' + idx, el, 'transform', 'translate(' + r1(pos.x) + ' ' + r1(pos.y) + ')');
          setAttr('rp' + idx, el, 'opacity', r2(fade * alpha));
        }
      }

      var mavEl = refs.mavDroplets[j];
      var mph = (t % period) / period;
      if (alpha <= 0.01 || mph > 0.90) {
        setAttr('md' + j, mavEl, 'opacity', 0);
      } else {
        var mu = mph / 0.90;
        var mpos = samplePolyline(src.ambientMavPath, mu);
        var mfade = mu < 0.08 ? mu / 0.08 : (mu > 0.90 ? (1 - mu) / 0.10 : 1);
        setAttr('md' + j, mavEl, 'transform', 'translate(' + r1(mpos.x) + ' ' + r1(mpos.y) + ')');
        setAttr('md' + j, mavEl, 'opacity', r2(mfade * alpha));
      }
    }
  }

  function hideAllDroplets() {
    for (var i = 0; i < refs.rmsPackets.length; i++) {
      setAttr('rp' + i, refs.rmsPackets[i], 'opacity', 0);
    }
    for (var j = 0; j < refs.mavDroplets.length; j++) {
      setAttr('md' + j, refs.mavDroplets[j], 'opacity', 0);
    }
  }

  function applyGaugesAndGuides(rmsLevel, mavLevel, t, rmsSplash, mavSplash) {
    var rClamped = clamp(rmsLevel, 0, data.fullRMS);
    var mClamped = clamp(mavLevel, 0, data.fullMAV);
    var rmsShiftY = valToY(rClamped) - valToY(data.fullRMS);
    var mavShiftY = valToY(mClamped) - valToY(data.fullMAV);

    setAttr('gRms', refs.guideRms, 'transform', 'translate(0 ' + r1(rmsShiftY) + ')');
    setAttr('gMav', refs.guideMav, 'transform', 'translate(0 ' + r1(mavShiftY) + ')');
    setAttr('lRms', refs.rmsLiquid, 'transform', 'translate(0 ' + r1(rmsShiftY) + ')');
    setAttr('lMav', refs.mavLiquid, 'transform', 'translate(0 ' + r1(mavShiftY) + ')');

    var rmsAmp = 3.0 + rmsSplash * 4.5;
    var mavAmp = 2.4 + mavSplash * 3.8;
    setAttr('wRms', refs.rmsWave, 'd', wavePath(1126, 88, 408, rmsAmp, t * 2.6));
    setAttr('wMav', refs.mavWave, 'd', wavePath(1306, 88, 450, mavAmp, t * 1.85 + 1.7));
  }

  function applyFractionWaves(t) {
    setAttr('wNum', refs.fracNumWave, 'd', wavePath(1496, 88, 396, 2.2, t * 2.15 + 0.9));
    setAttr('wDen', refs.fracDenWave, 'd', wavePath(1496, 88, 512, 1.9, t * 1.55 + 2.8));
  }

  function applyQuotient(text, opacity, scale) {
    setText('quot', refs.quotient, text);
    setAttr('quot', refs.quotient, 'opacity', r2(opacity));
    if (Math.abs(scale - 1) > 0.002) {
      setAttr(
        'quot',
        refs.quotient,
        'transform',
        'translate(1668 492) scale(' + r2(scale) + ') translate(-1668 -492)'
      );
    } else {
      setAttr('quot', refs.quotient, 'transform', 'translate(0 0)');
    }
  }

  function applyFractionMove(numP, denP, numAlpha, denAlpha, trackAlpha) {
    var ne = easeInOutCubic(numP);
    var de = easeInOutCubic(denP);
    var nDx = lerp(NUM_FROM_GAUGE_DX, 0, ne);
    var nDy = lerp(NUM_FROM_GAUGE_DY, 0, ne) - 12 * Math.sin(Math.PI * ne);
    var dDx = lerp(DEN_FROM_GAUGE_DX, 0, de);
    var dDy = lerp(DEN_FROM_GAUGE_DY, 0, de) + 26 * Math.sin(Math.PI * de);

    setAttr('fNum', refs.fracNum, 'transform', 'translate(' + r1(nDx) + ' ' + r1(nDy) + ')');
    setAttr('fNum', refs.fracNum, 'opacity', r2(numAlpha));
    setAttr('fDen', refs.fracDen, 'transform', 'translate(' + r1(dDx) + ' ' + r1(dDy) + ')');
    setAttr('fDen', refs.fracDen, 'opacity', r2(denAlpha));
    setAttr('tNum', refs.trackNum, 'opacity', r2(trackAlpha));
    setAttr('tDen', refs.trackDen, 'opacity', r2(trackAlpha));
  }

  function renderDrain(dp, t, showFrac, showBracket) {
    var levelScale = 1 - dp;
    applyStemsFull(-36 * dp, 1 - dp);
    applyAmbientPulses(t, 0);
    hideAllDroplets();
    applyGaugesAndGuides(data.fullRMS * levelScale, data.fullMAV * levelScale, t, 0, 0);
    applyFractionWaves(t);

    // Smoothly transition numeric readouts back to en-dash
    if (dp < 0.35) {
      var fo = 1 - dp / 0.35;
      setText('vRms', refs.rmsVal, data.fullRmsStr);
      setAttr('vRms', refs.rmsVal, 'opacity', r2(fo));
      setText('vMav', refs.mavVal, data.fullMavStr);
      setAttr('vMav', refs.mavVal, 'opacity', r2(fo));
      applyQuotient(showFrac ? data.fullSfStr : EN_DASH, fo, 1);
    } else {
      var fi = clamp((dp - 0.35) / 0.35, 0, 1);
      setText('vRms', refs.rmsVal, EN_DASH);
      setAttr('vRms', refs.rmsVal, 'opacity', r2(fi));
      setText('vMav', refs.mavVal, EN_DASH);
      setAttr('vMav', refs.mavVal, 'opacity', r2(fi));
      applyQuotient(EN_DASH, fi, 1);
    }

    var fracFade = showFrac ? clamp(1 - dp / 0.45, 0, 1) : 0;
    applyFractionMove(1, 1, fracFade, fracFade, lerp(0.22, 0.62, fracFade));

    if (showBracket) {
      setAttr('brk', refs.diffBracket, 'opacity', r2(clamp(1 - dp / 0.45, 0, 1)));
      setAttr('brk', refs.diffBracket, 'transform', 'translate(0 0)');
    } else {
      setAttr('brk', refs.diffBracket, 'opacity', 0);
    }
  }

  function renderStep0(t) {
    applyStemsFull(0, 1);
    applyAmbientPulses(t, 1);
    applyAmbientDroplets(t, 1);
    applyGaugesAndGuides(data.fullRMS, data.fullMAV, t, 0, 0);
    applyFractionWaves(t);

    setText('vRms', refs.rmsVal, data.fullRmsStr);
    setAttr('vRms', refs.rmsVal, 'opacity', 1);
    setText('vMav', refs.mavVal, data.fullMavStr);
    setAttr('vMav', refs.mavVal, 'opacity', 1);

    applyFractionMove(0, 0, 0, 0, 0.25);
    applyQuotient(EN_DASH, 1, 1);
    setAttr('brk', refs.diffBracket, 'opacity', 0);
  }

  function renderStep1(t, localT) {
    // 8.0 s cycle: columns lift from guides into fraction, quotient 2.00 holds 4.7 s
    var CYCLE = 8.0;
    var cT = localT % CYCLE;

    applyStemsFull(0, 1);
    applyAmbientPulses(t, 1);
    applyAmbientDroplets(t, 1);
    applyGaugesAndGuides(data.fullRMS, data.fullMAV, t, 0, 0);
    applyFractionWaves(t);

    setText('vRms', refs.rmsVal, data.fullRmsStr);
    setAttr('vRms', refs.rmsVal, 'opacity', 1);
    setText('vMav', refs.mavVal, data.fullMavStr);
    setAttr('vMav', refs.mavVal, 'opacity', 1);
    setAttr('brk', refs.diffBracket, 'opacity', 0);

    if (cT < 0.45) {
      var aIn = easeOutCubic(cT / 0.45);
      applyFractionMove(0, 0, aIn, aIn, lerp(0.25, 0.85, aIn));
      applyQuotient(EN_DASH, 1, 1);
    } else if (cT < 2.10) {
      var np = clamp((cT - 0.45) / 1.40, 0, 1);
      var dp = clamp((cT - 0.70) / 1.40, 0, 1);
      applyFractionMove(np, dp, 1, 1, 0.90);
      applyQuotient(EN_DASH, 1, 1);
    } else if (cT < 2.50) {
      applyFractionMove(1, 1, 1, 1, lerp(0.90, 0.62, (cT - 2.10) / 0.40));
      if (cT < 2.24) {
        applyQuotient(EN_DASH, r2(1 - (cT - 2.10) / 0.14), 1);
      } else {
        var qp = (cT - 2.24) / 0.26;
        var sc = lerp(1.16, 1.0, easeOutBackSoft(qp));
        applyQuotient(data.fullSfStr, r2(clamp(qp * 1.4, 0, 1)), sc);
      }
    } else if (cT < 7.15) {
      // Hold finished state for 4.65 s
      applyFractionMove(1, 1, 1, 1, 0.62);
      applyQuotient(data.fullSfStr, 1, 1);
    } else if (cT < 7.90) {
      var fp = easeInOutCubic((cT - 7.15) / 0.75);
      applyFractionMove(1 - fp * 0.14, 1 - fp * 0.14, 1 - fp, 1 - fp, lerp(0.62, 0.25, fp));
      if (cT < 7.45) {
        applyQuotient(data.fullSfStr, 1 - (cT - 7.15) / 0.30, 1);
      } else if (cT < 7.85) {
        applyQuotient(EN_DASH, (cT - 7.45) / 0.40, 1);
      } else {
        applyQuotient(EN_DASH, 1, 1);
      }
    } else {
      applyFractionMove(0, 0, 0, 0, 0.25);
      applyQuotient(EN_DASH, 1, 1);
    }
  }

  function renderReplayAndHold(t, localT, beatDur, withBracket) {
    var INTRO = 0.55;
    var CYCLE = 9.6;

    // Smooth entry drain from the prior step's full state (no restart snap)
    if (localT < INTRO) {
      renderDrain(easeInOutCubic(localT / INTRO), t, true, false);
      return;
    }

    var cT = (localT - INTRO) % CYCLE;
    var N = data.N;
    var replayEnd = N * beatDur;
    var settleEnd = replayEnd + 0.45;
    var fracStart = settleEnd;
    var fracDur = withBracket ? 0.70 : 0.75;
    var fracEnd = fracStart + fracDur + 0.15;
    var holdEnd = withBracket ? 8.95 : 9.00;

    if (cT >= holdEnd) {
      renderDrain(easeInOutCubic((cT - holdEnd) / (CYCLE - holdEnd)), t, true, withBracket);
      return;
    }

    applyFractionWaves(t);

    // 1. Update stems, streaming one sample per beat from the right
    if (cT < replayEnd) {
      var b = Math.min(N - 1, Math.floor(cT / beatDur));
      var bp = (cT - b * beatDur) / beatDur;
      var slideP = easeOutCubic(clamp(bp / 0.58, 0, 1));

      for (var i = 0; i < N; i++) {
        var st = refs.stems[i];
        if (i > b) {
          setAttr('st' + i, st.g, 'opacity', 0);
          continue;
        }

        if (i < b) {
          var prevSlot = (N - 1) - (b - 1 - i);
          var sx = slotToX(prevSlot - slideP, N);
          setAttr('st' + i, st.g, 'transform', 'translate(' + r1(sx) + ' 0)');
          setAttr('st' + i, st.g, 'opacity', 1);
          if (st.val !== 0) {
            setAttr('stO' + i, st.stemOuter, 'y2', st.yEnd);
            setAttr('stI' + i, st.stemInner, 'y2', st.yEnd);
            setAttr('stD' + i, st.dot, 'cy', st.yEnd);
            setAttr('stID' + i, st.innerDot, 'cy', st.yEnd);
            setAttr('stP' + i, st.pulse, 'cy', st.yEnd);
            setAttr('stP' + i, st.pulse, 'opacity', 0);
            setAttr('stB' + i, st.badgeG, 'opacity', 1);
          }
        } else {
          // Newest sample entering slot 7 at the right
          var enterSlot = (N - 1) + 0.42 * (1 - easeOutCubic(clamp(bp / 0.35, 0, 1)));
          var ex = slotToX(enterSlot, N);
          var eOp = clamp(bp / 0.16, 0, 1);
          setAttr('st' + i, st.g, 'transform', 'translate(' + r1(ex) + ' 0)');
          setAttr('st' + i, st.g, 'opacity', r2(eOp));

          if (st.val !== 0) {
            var grow = easeOutCubic(clamp(bp / 0.36, 0, 1));
            var yTip = valToY(st.val * grow);
            setAttr('stO' + i, st.stemOuter, 'y2', r1(yTip));
            setAttr('stI' + i, st.stemInner, 'y2', r1(yTip));
            setAttr('stD' + i, st.dot, 'cy', r1(yTip));
            setAttr('stID' + i, st.innerDot, 'cy', r1(yTip));
            setAttr('stP' + i, st.pulse, 'cy', r1(yTip));
            setAttr('stB' + i, st.badgeG, 'opacity', r2(clamp((bp - 0.28) / 0.24, 0, 1)));

            if (bp > 0.30 && bp < 0.90) {
              var pu = (bp - 0.30) / 0.60;
              setAttr('stP' + i, st.pulse, 'r', r1(12 + pu * 20));
              setAttr('stP' + i, st.pulse, 'opacity', r2((1 - pu) * 0.65));
            } else {
              setAttr('stP' + i, st.pulse, 'opacity', 0);
            }
          }
        }
      }

      // 2. Drive replay droplet bursts and accumulate exact squared/plain magnitudes
      var rmsAccum = 0;
      var mavAccum = 0;
      var rmsSplash = 0;
      var mavSplash = 0;
      var nz = data.nonzero;

      for (var j = 0; j < nz.length; j++) {
        var src = nz[j];
        var tBeat = src.idx * beatDur;

        // 4 RMS packets per pulse -> sumSq / N
        for (var k = 0; k < PACKETS_PER_PULSE; k++) {
          var pIdx = j * PACKETS_PER_PULSE + k;
          var pEl = refs.rmsPackets[pIdx];
          var launchT = tBeat + RMS_LAUNCH_DELAY + k * RMS_STAGGER;
          var arriveT = launchT + RMS_FLIGHT_DUR;
          var u = (cT - launchT) / RMS_FLIGHT_DUR;

          if (u >= 0 && u <= 1) {
            var pos = samplePolyline(src.replayRmsPath, u);
            var fade = u < 0.08 ? u / 0.08 : (u > 0.90 ? (1 - u) / 0.10 : 1);
            setAttr('rp' + pIdx, pEl, 'transform', 'translate(' + r1(pos.x) + ' ' + r1(pos.y) + ')');
            setAttr('rp' + pIdx, pEl, 'opacity', r2(fade));
          } else {
            setAttr('rp' + pIdx, pEl, 'opacity', 0);
          }

          var fillP = clamp((cT - (arriveT - 0.08)) / 0.18, 0, 1);
          rmsAccum += (src.sqContrib / PACKETS_PER_PULSE) * easeOutCubic(fillP);

          var dtR = cT - (arriveT - 0.04);
          if (dtR >= 0 && dtR < 1.1) {
            rmsSplash += 0.45 * Math.exp(-dtR * 3.8);
          }
        }

        // 1 MAV droplet per pulse -> sumAbs / N
        var mEl = refs.mavDroplets[j];
        var mLaunchT = tBeat + MAV_LAUNCH_DELAY;
        var mArriveT = mLaunchT + MAV_FLIGHT_DUR;
        var mu = (cT - mLaunchT) / MAV_FLIGHT_DUR;

        if (mu >= 0 && mu <= 1) {
          var mpos = samplePolyline(src.replayMavPath, mu);
          var mfade = mu < 0.08 ? mu / 0.08 : (mu > 0.90 ? (1 - mu) / 0.10 : 1);
          setAttr('md' + j, mEl, 'transform', 'translate(' + r1(mpos.x) + ' ' + r1(mpos.y) + ')');
          setAttr('md' + j, mEl, 'opacity', r2(mfade));
        } else {
          setAttr('md' + j, mEl, 'opacity', 0);
        }

        var mFillP = clamp((cT - (mArriveT - 0.10)) / 0.22, 0, 1);
        mavAccum += src.absContrib * easeOutCubic(mFillP);

        var dtM = cT - (mArriveT - 0.06);
        if (dtM >= 0 && dtM < 1.1) {
          mavSplash += 0.9 * Math.exp(-dtM * 3.4);
        }
      }

      applyGaugesAndGuides(
        Math.sqrt(Math.max(0, rmsAccum)),
        Math.max(0, mavAccum),
        t,
        Math.min(1.2, rmsSplash),
        Math.min(1.2, mavSplash)
      );

      setText('vRms', refs.rmsVal, EN_DASH);
      setAttr('vRms', refs.rmsVal, 'opacity', 1);
      setText('vMav', refs.mavVal, EN_DASH);
      setAttr('vMav', refs.mavVal, 'opacity', 1);
      applyFractionMove(0, 0, 0, 0, 0.22);
      applyQuotient(EN_DASH, 1, 1);
      setAttr('brk', refs.diffBracket, 'opacity', 0);
      return;
    }

    // 3. Full frame reached: settle, reveal readouts, stack fraction, hold
    applyStemsFull(0, 1);
    var ambAlpha = clamp((cT - replayEnd) / 0.45, 0, 1);
    applyAmbientPulses(t, ambAlpha);
    applyAmbientDroplets(t, ambAlpha);
    applyGaugesAndGuides(data.fullRMS, data.fullMAV, t, 0, 0);

    // Crossfade gauge readouts from en-dash to exact calculated values
    if (cT < replayEnd + 0.16) {
      var fo = 1 - (cT - replayEnd) / 0.16;
      setText('vRms', refs.rmsVal, EN_DASH);
      setAttr('vRms', refs.rmsVal, 'opacity', r2(fo));
      setText('vMav', refs.mavVal, EN_DASH);
      setAttr('vMav', refs.mavVal, 'opacity', r2(fo));
    } else if (cT < settleEnd) {
      var fi = clamp((cT - (replayEnd + 0.16)) / 0.29, 0, 1);
      setText('vRms', refs.rmsVal, data.fullRmsStr);
      setAttr('vRms', refs.rmsVal, 'opacity', r2(fi));
      setText('vMav', refs.mavVal, data.fullMavStr);
      setAttr('vMav', refs.mavVal, 'opacity', r2(fi));
    } else {
      setText('vRms', refs.rmsVal, data.fullRmsStr);
      setAttr('vRms', refs.rmsVal, 'opacity', 1);
      setText('vMav', refs.mavVal, data.fullMavStr);
      setAttr('vMav', refs.mavVal, 'opacity', 1);
    }

    // Orange caliper bracket reveals the RMS vs MAV height difference in Step 3
    if (withBracket && cT >= fracStart) {
      var bpIn = easeOutCubic(clamp((cT - fracStart) / 0.60, 0, 1));
      var breathe = cT >= fracEnd ? 0.90 + 0.10 * Math.sin((cT - fracEnd) * 3.1) : 1.0;
      setAttr('brk', refs.diffBracket, 'opacity', r2(bpIn * breathe));
      setAttr('brk', refs.diffBracket, 'transform', 'translate(' + r1(-8 * (1 - bpIn)) + ' 0)');
    } else {
      setAttr('brk', refs.diffBracket, 'opacity', 0);
    }

    // Move RMS and MAV liquid blocks into the fraction and reveal quotient
    if (cT < fracStart) {
      applyFractionMove(0, 0, 0, 0, 0.22);
      applyQuotient(EN_DASH, 1, 1);
    } else if (cT < fracEnd) {
      var np = clamp((cT - fracStart) / fracDur, 0, 1);
      var dp = clamp((cT - (fracStart + 0.15)) / fracDur, 0, 1);
      var fIn = clamp((cT - fracStart) / 0.22, 0, 1);
      applyFractionMove(np, dp, fIn, fIn, lerp(0.22, 0.88, fIn));
      applyQuotient(EN_DASH, 1, 1);
    } else if (cT < fracEnd + 0.30) {
      applyFractionMove(1, 1, 1, 1, lerp(0.88, 0.62, (cT - fracEnd) / 0.30));
      var qRel = cT - fracEnd;
      if (qRel < 0.12) {
        applyQuotient(EN_DASH, r2(1 - qRel / 0.12), 1);
      } else {
        var qIn = (qRel - 0.12) / 0.18;
        applyQuotient(data.fullSfStr, r2(clamp(qIn * 1.4, 0, 1)), lerp(1.15, 1.0, easeOutBackSoft(qIn)));
      }
    } else {
      applyFractionMove(1, 1, 1, 1, 0.62);
      applyQuotient(data.fullSfStr, 1, 1);
    }
  }

  Scene.register(SLIDE_ID, {
    setup: function (api) {
      attrCache = {};
      ready = false;
      currentStep = 0;

      if (!api || !api.slide) return;
      var built = buildDataAndParts(api.slide);
      if (!built) return;

      data = built.data;
      refs = built.refs;
      ready = true;
    },

    step: function (n) {
      var s = parseInt(n, 10);
      if (isNaN(s) || s < 0) s = 0;
      if (s > 3) s = 3;
      currentStep = s;
    },

    draw: function (api, t) {
      if (!ready || !refs || !data) return;
      var time = typeof t === 'number' && isFinite(t) ? t : 0;
      var started = api && typeof api.stepStarted === 'number' && isFinite(api.stepStarted) ? api.stepStarted : 0;
      var localT = Math.max(0, time - started);

      if (currentStep === 0) {
        renderStep0(time);
      } else if (currentStep === 1) {
        renderStep1(time, localT);
      } else if (currentStep === 2) {
        renderReplayAndHold(time, localT, 0.60, false);
      } else {
        renderReplayAndHold(time, localT, 0.50, true);
      }
    },

    dispose: function () {
      if (refs) {
        if (refs.frameTicksG) refs.frameTicksG.replaceChildren();
        if (refs.stemsG) refs.stemsG.replaceChildren();
        if (refs.flowRmsG) refs.flowRmsG.replaceChildren();
        if (refs.flowMavG) refs.flowMavG.replaceChildren();
      }
      ready = false;
      currentStep = 0;
      data = null;
      refs = null;
      attrCache = null;
    }
  });
})();
