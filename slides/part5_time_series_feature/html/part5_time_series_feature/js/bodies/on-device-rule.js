(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const THRESHOLD = 2.0;
  const CYCLE = 8.5;
  const SPEED_PX = 110;
  const WHEEL_RADIUS = 10;

  let els = null;
  let wholeRms = null;
  let rmsText = '–';
  let loopWidth = 0;
  let curveTable = [];
  let curveLen = 0;
  let distPark = 0;

  let currentStep = 1;
  let prevStep = 0;
  let loopStart = 0;
  let phaseOffset = 0;
  let lastWagonText = '';

  function el(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) {
      node.setAttribute(k, String(attrs[k]));
    }
    return node;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function easeInOut(u) {
    const x = clamp(u, 0, 1);
    return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
  }

  function easeOut(u) {
    const x = clamp(u, 0, 1);
    return 1 - (1 - x) * (1 - x);
  }

  function easeOutBack(u) {
    const x = clamp(u, 0, 1);
    const c1 = 1.15;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2);
  }

  // Exact value-to-pixel mapping functions
  function valToY(v) {
    return 474 - (v / 20) * 170;
  }

  function gaugeValToY(v) {
    return 492 - clamp(v, 0, 4) * 50;
  }

  // Cubic Bezier for diverging Review track: P0(1140,622), P1(1260,622), P2(1340,512), P3(1460,512)
  function evalReviewBezier(u) {
    const m = 1 - u;
    const m2 = m * m;
    const u2 = u * u;
    const x = m2 * m * 1140 + 3 * m2 * u * 1260 + 3 * m * u2 * 1340 + u2 * u * 1460;
    const y = m2 * m * 622 + 3 * m2 * u * 622 + 3 * m * u2 * 512 + u2 * u * 512;
    const dx = 3 * m2 * (1260 - 1140) + 6 * m * u * (1340 - 1260) + 3 * u2 * (1460 - 1340);
    const dy = 3 * m2 * (622 - 622) + 6 * m * u * (512 - 622) + 3 * u2 * (512 - 512);
    const angle = Math.atan2(dy, dx) * (180 / Math.PI);
    return { x: x, y: y, angle: angle };
  }

  function buildCurveTable() {
    const steps = 80;
    curveTable = [];
    let acc = 0;
    let prev = evalReviewBezier(0);
    curveTable.push({ s: 0, x: prev.x, y: prev.y, angle: prev.angle });
    for (let i = 1; i <= steps; i++) {
      const pt = evalReviewBezier(i / steps);
      acc += Math.hypot(pt.x - prev.x, pt.y - prev.y);
      curveTable.push({ s: acc, x: pt.x, y: pt.y, angle: pt.angle });
      prev = pt;
    }
    curveLen = acc;
    distPark = 310 + curveLen + (1555 - 1460);
  }

  function sampleTrack(dist) {
    if (dist <= 310) {
      return { x: 830 + dist, y: 622, angle: 0 };
    }
    const s = dist - 310;
    if (s >= curveLen) {
      return { x: 1460 + (s - curveLen), y: 512, angle: 0 };
    }
    let lo = 0;
    let hi = curveTable.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (curveTable[mid].s <= s) lo = mid;
      else hi = mid;
    }
    const a = curveTable[lo];
    const b = curveTable[hi];
    const frac = b.s > a.s ? (s - a.s) / (b.s - a.s) : 0;
    return {
      x: lerp(a.x, b.x, frac),
      y: lerp(a.y, b.y, frac),
      angle: lerp(a.angle, b.angle, frac),
    };
  }

  function buildSleepers(group) {
    group.textContent = '';
    const sleeperStyle = {
      fill: 'var(--sk-pale-border)',
      stroke: 'var(--sk-blue-line)',
      'stroke-width': '1.5',
      rx: '1.5',
    };

    // Straight incoming + Routine track sleepers (y center 622)
    for (let x = 746; x <= 1914; x += 24) {
      if (x >= 1118 && x <= 1228) continue; // clear switch frog plate
      group.appendChild(
        el('rect', Object.assign({ x: x - 4, y: 606, width: 8, height: 32 }, sleeperStyle))
      );
    }

    // Curved Review branch sleepers
    for (let d = 96; d < curveLen - 12; d += 24) {
      const pt = sampleTrack(310 + d);
      const r = el('rect', Object.assign({ x: -4, y: -16, width: 8, height: 32 }, sleeperStyle));
      r.setAttribute(
        'transform',
        'translate(' + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1) + ') rotate(' + pt.angle.toFixed(1) + ')'
      );
      group.appendChild(r);
    }

    // Straight upper Review track sleepers (y center 512)
    for (let x = 1468; x <= 1914; x += 24) {
      group.appendChild(
        el('rect', Object.assign({ x: x - 4, y: 496, width: 8, height: 32 }, sleeperStyle))
      );
    }
  }

  function buildGaugeGraduations(group) {
    group.textContent = '';
    for (let i = 1; i <= 15; i++) {
      const v = i * 0.25;
      if (Math.abs(v - 2.0) < 1e-6) continue;
      const y = gaugeValToY(v);
      const isHalf = i % 2 === 0;
      group.appendChild(
        el('line', {
          x1: 859,
          y1: y.toFixed(1),
          x2: isHalf ? 872 : 866,
          y2: y.toFixed(1),
          stroke: 'var(--sk-pale-border)',
          'stroke-width': isHalf ? '2.2' : '1.6',
          'stroke-linecap': 'round',
        })
      );
    }
  }

  function buildTracePath(data) {
    const n = data.length;
    const samplesPerCol = 3.75;
    const totalCols = Math.round(n / samplesPerCol);
    const visibleCols = 180;
    loopWidth = totalCols * 3;

    const parts = [];
    for (let c = 0; c <= totalCols + visibleCols; c++) {
      const s0 = Math.floor(c * samplesPerCol);
      const s1 = Math.max(s0 + 1, Math.floor((c + 1) * samplesPerCol));
      let mn = Infinity;
      let mx = -Infinity;
      for (let i = s0; i < s1; i++) {
        const v = data[i % n];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      const x = c * 3;
      const yTop = valToY(mx).toFixed(1);
      const yBot = valToY(mn).toFixed(1);
      if (c === 0) {
        parts.push('M' + x + ' ' + yTop + 'L' + x + ' ' + yBot);
      } else {
        parts.push('L' + x + ' ' + yTop + 'L' + x + ' ' + yBot);
      }
    }
    return parts.join('');
  }

  function applyVisualState(state) {
    // Frame window & RMS guides
    els.frameWindow.setAttribute('opacity', state.frameOpacity.toFixed(3));
    const guideOp = wholeRms !== null ? state.guideOpacity.toFixed(3) : '0';
    els.rmsGuidePos.setAttribute('opacity', guideOp);
    els.rmsGuideNeg.setAttribute('opacity', guideOp);

    // Chute door lift
    els.chuteDoor.setAttribute('transform', 'translate(0 ' + (-state.chuteOpen * 32).toFixed(1) + ')');

    // Transfer pulse
    els.rmsTransfer.setAttribute('cx', state.pulseX.toFixed(1));
    els.rmsTransfer.setAttribute('cy', state.pulseY.toFixed(1));
    els.rmsTransfer.setAttribute('opacity', state.pulseOpacity.toFixed(3));

    // Gauge column & pointer
    const gv = clamp(state.gaugeVal, 0, 4);
    const blueVal = Math.min(gv, THRESHOLD);
    const overVal = Math.max(0, gv - THRESHOLD);

    const blueY = gaugeValToY(blueVal);
    els.gaugeFill.setAttribute('y', blueY.toFixed(1));
    els.gaugeFill.setAttribute('height', (492 - blueY).toFixed(1));

    const overY = gaugeValToY(gv);
    const threshY = gaugeValToY(THRESHOLD);
    els.gaugeFillOver.setAttribute('y', (overVal > 0 ? overY : threshY).toFixed(1));
    els.gaugeFillOver.setAttribute('height', (overVal > 0 ? threshY - overY : 0).toFixed(1));

    els.gaugePointer.setAttribute('transform', 'translate(0 ' + (-gv * 50).toFixed(1) + ')');

    // Switch lever, linkage rod, blades, and Review highlight
    const sw = clamp(state.switchAmt, 0, 1);
    const leverDeg = -28 + 56 * state.leverAmt;
    els.leverArm.setAttribute('transform', 'translate(1075 492) rotate(' + leverDeg.toFixed(2) + ')');
    els.leverKnob.setAttribute('fill', sw > 0.5 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    els.linkageRod.setAttribute('transform', 'translate(' + (sw * 18).toFixed(1) + ' 0)');

    const bladeDeg = -9 * sw;
    els.switchBlades.setAttribute('transform', 'translate(1140 622) rotate(' + bladeDeg.toFixed(2) + ')');
    const bladeFill = sw > 0.5 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
    els.bladeTop.setAttribute('fill', bladeFill);
    els.bladeBot.setAttribute('fill', bladeFill);

    els.reviewHighlight.setAttribute('opacity', (sw * 0.85).toFixed(3));
    if (els.reviewPlateRect) {
      els.reviewPlateRect.setAttribute(
        'stroke',
        state.reviewLit ? 'var(--sk-accent)' : 'var(--sk-blue-line)'
      );
    }

    // Wagon position, tilt, opacity, beacon, text, and wheels
    const pose = sampleTrack(state.wagonDist);
    els.wagon.setAttribute(
      'transform',
      'translate(' + pose.x.toFixed(1) + ' ' + pose.y.toFixed(1) + ') rotate(' + pose.angle.toFixed(2) + ')'
    );
    els.wagon.setAttribute('opacity', clamp(state.wagonOpacity, 0, 1).toFixed(3));
    els.wagonAccent.setAttribute('opacity', state.wagonAccent.toFixed(3));

    const label = state.showValue && wholeRms !== null ? rmsText : '–';
    if (label !== lastWagonText) {
      els.wagonVal.textContent = label;
      lastWagonText = label;
    }

    const wheelDeg = (state.wagonDist / WHEEL_RADIUS) * (180 / Math.PI);
    els.wheelL.setAttribute('transform', 'translate(-42 -10) rotate(' + wheelDeg.toFixed(1) + ')');
    els.wheelR.setAttribute('transform', 'translate(42 -10) rotate(' + wheelDeg.toFixed(1) + ')');
  }

  function evalStep1(dtStep, t) {
    const breathe = 0.48 + 0.1 * Math.sin(t * 2.2);
    const s = {
      frameOpacity: lerp(0.35, breathe, easeOut(dtStep / 0.6)),
      guideOpacity: easeOut(clamp((dtStep - 1.65) / 0.55, 0, 1)) * 0.9,
      chuteOpen: 0,
      pulseX: 722,
      pulseY: 474,
      pulseOpacity: 0,
      gaugeVal: 0,
      switchAmt: 0,
      leverAmt: 0,
      reviewLit: false,
      wagonDist: -60,
      wagonOpacity: 0,
      wagonAccent: 0,
      showValue: false,
    };

    // Chute opens & wagon emerges from scope exit to x = 830
    if (dtStep < 1.1) {
      const u = easeOut(dtStep / 0.8);
      s.wagonDist = lerp(-60, 0, u);
      s.wagonOpacity = easeOut(dtStep / 0.45);
      s.chuteOpen = Math.sin(clamp(dtStep / 1.0, 0, 1) * Math.PI);
    } else if (dtStep < 3.15) {
      // Wagon rolls toward gate at x = 1040 (dist = 210)
      const u = easeInOut((dtStep - 1.75) / 1.4);
      s.wagonDist = lerp(0, 210, u);
      s.wagonOpacity = 1;
    } else {
      s.wagonDist = 210;
      s.wagonOpacity = 1;
    }

    // Transfer pulse travels from scope frame edge to wagon
    if (dtStep >= 1 && dtStep <= 1.7) {
      const p = easeInOut((dtStep - 1) / 0.7);
      s.pulseX = lerp(722, 830, p);
      s.pulseY = lerp(474, 576, p) - Math.sin(p * Math.PI) * 28;
      s.pulseOpacity = Math.sin(p * Math.PI);
    }

    s.showValue = dtStep >= 1.65;
    return s;
  }

  function evalStep2(dtStep, t) {
    const targetRms = wholeRms !== null ? wholeRms : 0;
    const above = wholeRms !== null && wholeRms > THRESHOLD;
    const s = {
      frameOpacity: 0.48 + 0.1 * Math.sin(t * 2.2),
      guideOpacity: 0.9,
      chuteOpen: 0,
      pulseX: 1040,
      pulseY: 544,
      pulseOpacity: 0,
      gaugeVal: 0,
      switchAmt: 0,
      leverAmt: 0,
      reviewLit: false,
      wagonDist: 210,
      wagonOpacity: 1,
      wagonAccent: 0,
      showValue: true,
    };

    // Pulse travels from waiting wagon up into gauge base
    if (dtStep < 0.55) {
      const p = easeInOut(dtStep / 0.55);
      s.pulseX = lerp(1040, 878, p);
      s.pulseY = lerp(544, 492, p) - Math.sin(p * Math.PI) * 18;
      s.pulseOpacity = Math.sin(p * Math.PI);
    }

    // Gauge column rises past threshold 2 to calculated RMS
    const gProg = easeOut(clamp((dtStep - 0.35) / 1.25, 0, 1));
    s.gaugeVal = targetRms * gProg;

    // Switch throws as gauge crosses threshold 2
    if (above && dtStep >= 1.2) {
      const swU = clamp((dtStep - 1.2) / 0.55, 0, 1);
      s.switchAmt = easeInOut(swU);
      s.leverAmt = easeOutBack(swU);
      s.wagonAccent = s.switchAmt;
    }

    // Wagon rolls through switch onto Review track and parks at x = 1555
    if (above && dtStep >= 1.75) {
      const wU = easeInOut(clamp((dtStep - 1.75) / 1.7, 0, 1));
      s.wagonDist = lerp(210, distPark, wU);
      s.reviewLit = wU > 0.75;
    }

    return s;
  }

  function evalCycle(phase, t) {
    const targetRms = wholeRms !== null ? wholeRms : 0;
    const above = wholeRms !== null && wholeRms > THRESHOLD;
    const s = {
      frameOpacity: 0.45 + 0.08 * Math.sin(t * 2.2),
      guideOpacity: 0.9,
      chuteOpen: 0,
      pulseX: 722,
      pulseY: 474,
      pulseOpacity: 0,
      gaugeVal: 0,
      switchAmt: 0,
      leverAmt: 0,
      reviewLit: false,
      wagonDist: 0,
      wagonOpacity: 1,
      wagonAccent: 0,
      showValue: true,
    };

    if (phase < 0.85) {
      // 0.00 - 0.85 s: Frame capture, chute opens, wagon emerges & receives RMS
      const u = easeOut(phase / 0.75);
      s.frameOpacity = 0.5 + 0.25 * Math.sin((phase / 0.85) * Math.PI);
      s.guideOpacity = easeOut(clamp((phase - 0.65) / 0.2, 0, 1)) * 0.9;
      s.chuteOpen = Math.sin((phase / 0.85) * Math.PI);
      s.wagonDist = lerp(-60, 0, u);
      s.wagonOpacity = easeOut(phase / 0.4);
      s.showValue = phase >= 0.65;

      if (phase >= 0.15 && phase <= 0.72) {
        const p = easeInOut((phase - 0.15) / 0.57);
        s.pulseX = lerp(722, 830, p);
        s.pulseY = lerp(474, 576, p) - Math.sin(p * Math.PI) * 26;
        s.pulseOpacity = Math.sin(p * Math.PI);
      }
    } else if (phase < 2.0) {
      // 0.85 - 2.00 s: Wagon rolls to gate (x = 1040, dist = 210)
      const u = easeInOut((phase - 0.85) / 1.15);
      s.wagonDist = lerp(0, 210, u);
    } else if (phase < 3.25) {
      // 2.00 - 3.25 s: Pulse to gauge, column rises past 2, switch throws
      s.wagonDist = 210;
      if (phase < 2.45) {
        const p = easeInOut((phase - 2.0) / 0.45);
        s.pulseX = lerp(1040, 878, p);
        s.pulseY = lerp(544, 492, p) - Math.sin(p * Math.PI) * 18;
        s.pulseOpacity = Math.sin(p * Math.PI);
      }
      const gU = easeOut(clamp((phase - 2.15) / 0.85, 0, 1));
      s.gaugeVal = targetRms * gU;

      if (above && phase >= 2.75) {
        const swU = clamp((phase - 2.75) / 0.48, 0, 1);
        s.switchAmt = easeInOut(swU);
        s.leverAmt = easeOutBack(swU);
        s.wagonAccent = s.switchAmt;
      }
    } else if (phase < 4.85) {
      // 3.25 - 4.85 s: Wagon takes curved Review track and settles at x = 1555
      s.gaugeVal = targetRms;
      s.switchAmt = above ? 1 : 0;
      s.leverAmt = above ? 1 : 0;
      s.wagonAccent = above ? 1 : 0;
      const wU = easeInOut((phase - 3.25) / 1.6);
      s.wagonDist = above ? lerp(210, distPark, wU) : 210;
      s.reviewLit = above && wU > 0.75;
    } else if (phase < 7.55) {
      // 4.85 - 7.55 s: Hold finished state (2.7 s)
      s.gaugeVal = targetRms;
      s.switchAmt = above ? 1 : 0;
      s.leverAmt = above ? 1 : 0;
      s.wagonAccent = above ? 1 : 0;
      s.wagonDist = above ? distPark : 210;
      s.reviewLit = above;
    } else {
      // 7.55 - 8.50 s: Smooth reset without jump
      const rU = easeInOut((phase - 7.55) / 0.95);
      s.gaugeVal = targetRms * (1 - rU);
      s.switchAmt = above ? 1 - rU : 0;
      s.leverAmt = above ? 1 - rU : 0;
      s.wagonAccent = above ? 1 - rU : 0;
      s.wagonDist = above ? lerp(distPark, distPark + 65, rU) : 210;
      s.wagonOpacity = 1 - easeOut(clamp(rU * 1.25, 0, 1));
      s.reviewLit = above && rU < 0.35;
      s.guideOpacity = 0.9 * (1 - rU * 0.5);
    }

    return s;
  }

  Scene.register('on-device-rule', {
    setup(api) {
      const q = function (id) {
        return api.slide.querySelector('#' + id);
      };
      const reviewPlate = q('on-device-rule-review-plate');

      els = {
        sleepers: q('on-device-rule-sleepers'),
        reviewHighlight: q('on-device-rule-review-highlight'),
        switchBlades: q('on-device-rule-switch-blades'),
        bladeTop: q('on-device-rule-blade-top'),
        bladeBot: q('on-device-rule-blade-bot'),
        linkageRod: q('on-device-rule-linkage-rod'),
        gaugeFill: q('on-device-rule-gauge-fill'),
        gaugeFillOver: q('on-device-rule-gauge-fill-over'),
        gaugeGraduations: q('on-device-rule-gauge-graduations'),
        gaugePointer: q('on-device-rule-gauge-pointer'),
        leverArm: q('on-device-rule-lever-arm'),
        leverKnob: q('on-device-rule-lever-knob'),
        frameWindow: q('on-device-rule-frame-window'),
        rmsGuidePos: q('on-device-rule-rms-guide-pos'),
        rmsGuideNeg: q('on-device-rule-rms-guide-neg'),
        trace: q('on-device-rule-trace'),
        chuteDoor: q('on-device-rule-chute-door'),
        rmsTransfer: q('on-device-rule-rms-transfer'),
        wagon: q('on-device-rule-wagon'),
        wagonAccent: q('on-device-rule-wagon-accent'),
        wagonVal: q('on-device-rule-wagon-val'),
        wheelL: q('on-device-rule-wheel-l'),
        wheelR: q('on-device-rule-wheel-r'),
        reviewPlateRect: reviewPlate ? reviewPlate.querySelector('rect') : null,
      };

      buildCurveTable();
      buildSleepers(els.sleepers);
      buildGaugeGraduations(els.gaugeGraduations);

      wholeRms = null;
      rmsText = '–';
      loopWidth = 0;
      lastWagonText = '';

      const data =
        typeof Signals !== 'undefined' && Signals && Signals.early && Signals.early.length
          ? Signals.early
          : null;

      if (data) {
        let sumSq = 0;
        for (let i = 0; i < data.length; i++) {
          sumSq += data[i] * data[i];
        }
        wholeRms = Math.sqrt(sumSq / data.length);
        rmsText = wholeRms.toFixed(2);

        const yPos = valToY(wholeRms).toFixed(1);
        const yNeg = valToY(-wholeRms).toFixed(1);
        els.rmsGuidePos.setAttribute('y1', yPos);
        els.rmsGuidePos.setAttribute('y2', yPos);
        els.rmsGuideNeg.setAttribute('y1', yNeg);
        els.rmsGuideNeg.setAttribute('y2', yNeg);

        els.trace.setAttribute('d', buildTracePath(data));
      }

      currentStep = 1;
      prevStep = 0;
      loopStart = 0;
      phaseOffset = 0;
    },

    step(n, api) {
      const started = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      if (n >= 3) {
        if (prevStep >= 3) {
          // Keep continuous cycle running seamlessly from step 3 into step 4
        } else if (prevStep === 2) {
          // Start at smooth exit/reset of the wagon parked at end of step 2
          loopStart = started;
          phaseOffset = 7.55;
        } else {
          // Direct jump to step 3 or 4 starts a fresh cycle cleanly
          loopStart = started;
          phaseOffset = 0;
        }
      }
      prevStep = n;
      currentStep = n;
    },

    draw(api, t) {
      if (!els) return;

      // Stream Signals.early smoothly from right to left inside scope clip
      if (loopWidth > 0) {
        const shift = (((t * SPEED_PX) % loopWidth) + loopWidth) % loopWidth;
        els.trace.setAttribute('transform', 'translate(' + (184 - shift).toFixed(2) + ' 0)');
      }

      const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      const dtStep = Math.max(0, t - stepStarted);

      let state;
      if (currentStep <= 1) {
        state = evalStep1(dtStep, t);
      } else if (currentStep === 2) {
        state = evalStep2(dtStep, t);
      } else {
        const elapsed = Math.max(0, t - loopStart);
        const phase = (phaseOffset + elapsed) % CYCLE;
        state = evalCycle(phase, t);
      }

      applyVisualState(state);
    },

    dispose() {
      els = null;
      curveTable = [];
      wholeRms = null;
      loopWidth = 0;
      lastWagonText = '';
      prevStep = 0;
    },
  });
})();
