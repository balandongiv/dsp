Scene.register('why-other-ratios', (function () {
  'use strict';

  var SLIDE_ID = 'why-other-ratios';
  var SVG_NS = 'http://www.w3.org/2000/svg';

  // Common horizontal shaft centerline (verified across shaft, rotor, bearings, fan clips)
  var CY = 660;
  var TWO_PI = Math.PI * 2;
  var RAD_TO_DEG = 180 / Math.PI;

  // Motion timing (incommensurate periods prevent robotic lock-in between independent systems)
  var TURN_PERIOD = 3.6;        // seconds per shaft revolution (clockwise viewed from left/drive end)
  var OMEGA = TWO_PI / TURN_PERIOD;
  var BALL_SPIN_RATIO = 2.0;    // illustrative bearing-ball spin relative to shaft rotation
  var WAVE_PERIOD = 2.05;       // seconds per ultrasound wave pulse cycle
  var CABLE_PERIOD = 4.7;       // seconds per quiet cable micro-sway cycle

  // Step transition durations (seconds)
  var SCALE_AXIS_DUR = 0.36;
  var SCALE_HEALTHY_DELAY = 0.14;
  var SCALE_HEALTHY_DUR = 0.38;
  var SCALE_CRITICAL_DELAY = 0.30;
  var SCALE_CRITICAL_DUR = 0.38;
  var SCALE_HIDE_DUR = 0.24;

  // Shaft geometry (clip x=762..910, y=638..682)
  var SHAFT_KEY_RADIUS = 17;    // center offset gives y=638..648 at top (sin=-1)
  var SHAFT_KEY_H = 10;
  var SHAFT_STRIPE_R = 20;      // radius gives y=672 at t=0
  var SHAFT_STRIPE_PHI0 = Math.asin(12 / SHAFT_STRIPE_R);

  // Rotor geometry (clip y=588..732)
  var ROTOR_BAR_RADIUS = 61.5;
  var ROTOR_BAR_MAX_H = 10;
  var ROTOR_BAR_MIN_H = 2;
  var PADDLE_RADIUS = 53;

  // Fan geometry (clip y=540..780)
  var FAN_R_IN = 30;
  var FAN_R_OUT_F = 112;
  var FAN_R_OUT_B = 114;
  var FAN_HALF_THICK_F = 9;
  var FAN_HALF_THICK_B = 8;

  // Reference marker right above the end of the shaft key
  var REF_X = 890;
  var REF_Y = 617;
  var REF_DOT_BASE_R = 3.5;
  var REF_DOT_PULSE_R = 2.8;
  var REF_APPROACH_WIN = 0.085; // fraction of revolution around top dead center
  var REF_RING_WIN = 0.16;      // fraction of revolution after passing top for ring bloom

  // Ultrasound wave geometry centered on probe tip (916, 594)
  var WAVE_CX = 916;
  var WAVE_CY = 594;
  var WAVE_A1 = 1.39;
  var WAVE_A2 = 0.275;
  var WAVE_COS1 = Math.cos(WAVE_A1);
  var WAVE_SIN1 = Math.sin(WAVE_A1);
  var WAVE_COS2 = Math.cos(WAVE_A2);
  var WAVE_SIN2 = Math.sin(WAVE_A2);
  var WAVE_R_MIN = 12;
  var WAVE_R_SPAN = 42;         // 12..54 puts initial t=0 arcs at r ≈ 20, 34, 48

  // Cooling airflow streams (independent periods and phases, moving left into grille & over fins)
  var FLOW_SPECS = [
    { key: 'flowIn1',  id: 'flow-in-1',  period: 1.92, phase: 0.16, base: 5, amp: 14 },
    { key: 'flowIn2',  id: 'flow-in-2',  period: 2.08, phase: 0.49, base: 5, amp: 14 },
    { key: 'flowIn3',  id: 'flow-in-3',  period: 1.84, phase: 0.81, base: 5, amp: 14 },
    { key: 'flowTop1', id: 'flow-top-1', period: 2.28, phase: 0.28, base: 6, amp: 16 },
    { key: 'flowTop2', id: 'flow-top-2', period: 2.46, phase: 0.68, base: 6, amp: 16 }
  ];

  var BALL_SPECS = [
    { id: 'front-ball-top-mark', cx: 968,  cy: 611, dir:  1, phaseDeg: 0  },
    { id: 'front-ball-bot-mark', cx: 968,  cy: 709, dir: -1, phaseDeg: 0  },
    { id: 'rear-ball-top-mark',  cx: 1598, cy: 611, dir:  1, phaseDeg: 37 },
    { id: 'rear-ball-bot-mark',  cx: 1598, cy: 709, dir: -1, phaseDeg: 37 }
  ];

  var state = {
    els: null,
    createdRing: false,
    step: 1,
    initialized: false,
    scaleMode: 'hidden',        // 'hidden' | 'reveal' | 'shown' | 'hide'
    fallbackStart: 0,
    lastT: 0,
    lastScaleAlpha: 0,
    hideFromAlpha: 1
  };

  function posMod(a, m) {
    return ((a % m) + m) % m;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function easeOutCubic(x) {
    var inv = 1 - x;
    return 1 - inv * inv * inv;
  }

  function f1(n) {
    return n.toFixed(1);
  }

  function f2(n) {
    return n.toFixed(2);
  }

  function wrap(el) {
    return el ? { el: el, cache: Object.create(null) } : null;
  }

  function setAttr(entry, name, val) {
    if (!entry) return;
    if (entry.cache[name] === val) return;
    entry.cache[name] = val;
    entry.el.setAttribute(name, val);
  }

  function query(root, suffix) {
    return wrap(root.querySelector('#' + SLIDE_ID + '-' + suffix));
  }

  function removeCreatedRing() {
    if (state.createdRing && state.els && state.els.refRing && state.els.refRing.el.parentNode) {
      state.els.refRing.el.parentNode.removeChild(state.els.refRing.el);
    }
    state.createdRing = false;
  }

  function resetState() {
    state.step = 1;
    state.initialized = false;
    state.scaleMode = 'hidden';
    state.fallbackStart = 0;
    state.lastT = 0;
    state.lastScaleAlpha = 0;
    state.hideFromAlpha = 1;
  }

  function setup(api) {
    removeCreatedRing();
    resetState();

    var slide = api && api.slide;
    if (!slide) {
      state.els = null;
      return;
    }

    var els = {
      scaleGroup:    query(slide, 'scale-group'),
      scaleAxis:     query(slide, 'scale-axis'),
      healthyGroup:  query(slide, 'healthy-group'),
      criticalGroup: query(slide, 'critical-group'),

      shaftKey:      query(slide, 'shaft-key'),
      shaftKeyShine: query(slide, 'shaft-key-shine'),
      shaftStripe:   query(slide, 'shaft-stripe'),

      rotorBars:     [],
      paddleTL:      query(slide, 'paddle-tl'),
      paddleBL:      query(slide, 'paddle-bl'),
      paddleTR:      query(slide, 'paddle-tr'),
      paddleBR:      query(slide, 'paddle-br'),

      fanFront:      [],
      fanBack:       [],

      balls:         [],
      flows:         [],

      refMarkGroup:  query(slide, 'shaft-ref-mark'),
      refDot:        query(slide, 'ref-dot'),
      refRing:       null,

      waves:         [],
      cablePath:     query(slide, 'cable-path')
    };

    var i;
    for (i = 0; i < 8; i++) {
      els.rotorBars.push(query(slide, 'rotor-bar-' + i));
      els.fanFront.push(query(slide, 'fan-blade-f' + i));
      els.fanBack.push(query(slide, 'fan-blade-b' + i));
    }

    for (i = 0; i < BALL_SPECS.length; i++) {
      els.balls.push({
        entry: query(slide, BALL_SPECS[i].id),
        spec: BALL_SPECS[i]
      });
    }

    for (i = 0; i < FLOW_SPECS.length; i++) {
      els.flows.push({
        entry: query(slide, FLOW_SPECS[i].id),
        spec: FLOW_SPECS[i]
      });
    }

    for (i = 0; i < 3; i++) {
      els.waves.push(query(slide, 'wave-' + i));
    }

    // Build a single flat expanding ring for the shaft reference mark (created once in setup)
    if (els.refMarkGroup) {
      var ring = slide.querySelector('#' + SLIDE_ID + '-ref-ring');
      if (!ring) {
        ring = document.createElementNS(SVG_NS, 'circle');
        ring.setAttribute('id', SLIDE_ID + '-ref-ring');
        ring.setAttribute('cx', String(REF_X));
        ring.setAttribute('cy', String(REF_Y));
        ring.setAttribute('r', '5.5');
        ring.setAttribute('fill', 'none');
        ring.setAttribute('stroke', 'var(--sk-accent)');
        ring.setAttribute('stroke-width', '2.2');
        ring.setAttribute('opacity', '0');
        els.refMarkGroup.el.insertBefore(ring, els.refDot ? els.refDot.el : null);
        state.createdRing = true;
      }
      els.refRing = wrap(ring);
    }

    state.els = els;
  }

  function step(n, api) {
    var prev = state.step;
    state.step = n;
    state.fallbackStart = state.lastT;

    if (!state.initialized) {
      state.initialized = true;
      // Direct jump on open to step 2 or 3 displays the scale immediately
      state.scaleMode = n >= 2 ? 'shown' : 'hidden';
      state.lastScaleAlpha = n >= 2 ? 1 : 0;
      return;
    }

    if (n === prev) return;

    if (prev < 2 && n >= 2) {
      // Sequential 1 -> 2 reveals axis/Healthy/Critical smoothly; direct jump 1 -> 3 shows immediately
      state.scaleMode = n === 2 ? 'reveal' : 'shown';
    } else if (prev >= 2 && n < 2) {
      state.hideFromAlpha = state.lastScaleAlpha > 0 ? state.lastScaleAlpha : 1;
      state.scaleMode = 'hide';
    } else {
      // 2 <-> 3 keeps the report markers completely unchanged and steady
      state.scaleMode = 'shown';
    }
  }

  function updateScale(els, t, api) {
    var start = (api && typeof api.stepStarted === 'number' && isFinite(api.stepStarted))
      ? api.stepStarted
      : state.fallbackStart;
    var elapsed = Math.max(0, t - start);

    if (state.scaleMode === 'hidden') {
      setAttr(els.scaleGroup, 'opacity', '0');
      setAttr(els.scaleAxis, 'opacity', '0');
      setAttr(els.healthyGroup, 'opacity', '0');
      setAttr(els.criticalGroup, 'opacity', '0');
      state.lastScaleAlpha = 0;
      return;
    }

    if (state.scaleMode === 'shown') {
      setAttr(els.scaleGroup, 'opacity', '1');
      setAttr(els.scaleAxis, 'opacity', '1');
      setAttr(els.healthyGroup, 'opacity', '1');
      setAttr(els.criticalGroup, 'opacity', '1');
      state.lastScaleAlpha = 1;
      return;
    }

    if (state.scaleMode === 'reveal') {
      var aAxis = easeOutCubic(clamp(elapsed / SCALE_AXIS_DUR, 0, 1));
      var aHealthy = easeOutCubic(clamp((elapsed - SCALE_HEALTHY_DELAY) / SCALE_HEALTHY_DUR, 0, 1));
      var aCritical = easeOutCubic(clamp((elapsed - SCALE_CRITICAL_DELAY) / SCALE_CRITICAL_DUR, 0, 1));

      setAttr(els.scaleGroup, 'opacity', '1');
      setAttr(els.scaleAxis, 'opacity', f2(aAxis));
      setAttr(els.healthyGroup, 'opacity', f2(aHealthy));
      setAttr(els.criticalGroup, 'opacity', f2(aCritical));
      state.lastScaleAlpha = 1;
      return;
    }

    // Smooth fade out when stepping back to step 1
    var k = clamp(elapsed / SCALE_HIDE_DUR, 0, 1);
    var groupOp = state.hideFromAlpha * (1 - easeOutCubic(k));
    setAttr(els.scaleGroup, 'opacity', groupOp <= 0.005 ? '0' : f2(groupOp));
    if (k >= 1) {
      setAttr(els.scaleAxis, 'opacity', '0');
      setAttr(els.healthyGroup, 'opacity', '0');
      setAttr(els.criticalGroup, 'opacity', '0');
    }
    state.lastScaleAlpha = groupOp;
  }

  function updateShaft(els, theta, t) {
    // Key begins at top dead center (phi = -pi/2) and moves clockwise (front side travels upward)
    var phiKey = -Math.PI / 2 + theta;
    var sKey = Math.sin(phiKey);
    var cKey = Math.cos(phiKey);

    var keyOp = cKey >= 0 ? 1 : clamp((cKey + 0.2) / 0.2, 0, 1);
    var keyY = CY + SHAFT_KEY_RADIUS * sKey - SHAFT_KEY_H / 2;

    if (keyOp <= 0.005) {
      setAttr(els.shaftKey, 'opacity', '0');
      setAttr(els.shaftKeyShine, 'opacity', '0');
    } else {
      setAttr(els.shaftKey, 'y', f1(keyY));
      setAttr(els.shaftKey, 'opacity', keyOp >= 0.995 ? '1' : f2(keyOp));

      var shineY = f1(keyY + 4);
      setAttr(els.shaftKeyShine, 'y1', shineY);
      setAttr(els.shaftKeyShine, 'y2', shineY);
      setAttr(els.shaftKeyShine, 'opacity', f2(0.8 * keyOp));
    }

    // Machined shaft stripe rotates smoothly along the visible front half
    var phiStripe = SHAFT_STRIPE_PHI0 + theta;
    var sStr = Math.sin(phiStripe);
    var cStr = Math.cos(phiStripe);
    var strOp = cStr > 0 ? Math.min(1, cStr * 1.4) * 0.7 : 0;

    if (strOp <= 0.005) {
      setAttr(els.shaftStripe, 'opacity', '0');
    } else {
      var strY = f1(CY + SHAFT_STRIPE_R * sStr);
      setAttr(els.shaftStripe, 'y1', strY);
      setAttr(els.shaftStripe, 'y2', strY);
      setAttr(els.shaftStripe, 'opacity', f2(strOp));
    }

    // Reference mark pulses gently each time the shaft key passes top dead center (12 o'clock)
    var turnPhase = posMod(t / TURN_PERIOD, 1);
    var distTop = Math.min(turnPhase, 1 - turnPhase);
    var dotPulse = distTop < REF_APPROACH_WIN
      ? Math.cos((distTop / REF_APPROACH_WIN) * (Math.PI / 2))
      : 0;

    setAttr(els.refDot, 'r', f1(REF_DOT_BASE_R + REF_DOT_PULSE_R * dotPulse));
    setAttr(els.refDot, 'fill', dotPulse > 0.2 ? 'var(--sk-accent)' : 'var(--sk-pale-strong)');

    if (els.refRing) {
      if (turnPhase < REF_RING_WIN && turnPhase > 0.002) {
        var rp = turnPhase / REF_RING_WIN;
        var ringOp = 0.85 * (1 - rp) * Math.min(1, rp * 5);
        var ringR = 5.5 + 6.5 * easeOutCubic(rp);
        setAttr(els.refRing, 'r', f1(ringR));
        setAttr(els.refRing, 'opacity', f2(ringOp));
      } else {
        setAttr(els.refRing, 'opacity', '0');
      }
    }
  }

  function updateRotor(els, theta) {
    var i, phi, s, c, bar, barH, barY, op, fill, sw;
    for (i = 0; i < 8; i++) {
      bar = els.rotorBars[i];
      if (!bar) continue;

      phi = i * (Math.PI / 4) + theta;
      s = Math.sin(phi);
      c = Math.cos(phi);

      if (c < -0.14) {
        setAttr(bar, 'opacity', '0');
        continue;
      }

      op = c >= -0.01 ? 1 : clamp((c + 0.14) / 0.13, 0, 1);
      barH = Math.max(ROTOR_BAR_MIN_H, ROTOR_BAR_MAX_H * Math.max(0, c));
      barY = CY + ROTOR_BAR_RADIUS * s - barH / 2;
      fill = c > 0.25 ? 'var(--sk-blue-mid)' : 'var(--sk-blue-band)';
      sw = c > 0.85 ? '2' : (c > 0.25 ? '1.8' : '1.5');

      setAttr(bar, 'y', f1(barY));
      setAttr(bar, 'height', f1(barH));
      setAttr(bar, 'fill', fill);
      setAttr(bar, 'stroke', 'var(--sk-navy)');
      setAttr(bar, 'stroke-width', sw);
      setAttr(bar, 'opacity', op >= 0.995 ? '1' : f2(op));
    }

    // Opposite end-ring paddles locked at top (-pi/2) and bottom (+pi/2) at t = 0
    updatePaddlePair(els.paddleTL, els.paddleTR, -Math.PI / 2 + theta);
    updatePaddlePair(els.paddleBL, els.paddleBR,  Math.PI / 2 + theta);
  }

  function updatePaddlePair(left, right, phi) {
    var s = Math.sin(phi);
    var c = Math.cos(phi);
    var op = clamp((c + 0.16) / 0.16, 0, 1);

    if (op <= 0.005) {
      setAttr(left, 'opacity', '0');
      setAttr(right, 'opacity', '0');
      return;
    }

    var h = 12 + 6 * Math.abs(s);
    var y = CY + PADDLE_RADIUS * s - h / 2;
    var yStr = f1(y);
    var hStr = f1(h);
    var opStr = op >= 0.995 ? '1' : f2(op);

    setAttr(left, 'y', yStr);
    setAttr(left, 'height', hStr);
    setAttr(left, 'opacity', opStr);
    setAttr(right, 'y', yStr);
    setAttr(right, 'height', hStr);
    setAttr(right, 'opacity', opStr);
  }

  function updateBearings(els, theta) {
    var baseDeg = theta * RAD_TO_DEG * BALL_SPIN_RATIO;
    var i, item, deg;
    for (i = 0; i < els.balls.length; i++) {
      item = els.balls[i];
      if (!item.entry) continue;
      deg = posMod(baseDeg * item.spec.dir + item.spec.phaseDeg, 360);
      setAttr(
        item.entry,
        'transform',
        'rotate(' + f1(deg) + ' ' + item.spec.cx + ' ' + item.spec.cy + ')'
      );
    }
  }

  function updateFan(els, theta) {
    var i, phi, s, c, yA, yB, pad, yTop, h;
    var front, back, fOp, bOp;

    for (i = 0; i < 8; i++) {
      phi = i * (Math.PI / 4) + theta;
      s = Math.sin(phi);
      c = Math.cos(phi);

      front = els.fanFront[i];
      back = els.fanBack[i];

      // Front blade (visible across near side, smooth cross-fade right at top/bottom edge c=0)
      if (front) {
        if (c <= -0.06) {
          setAttr(front, 'opacity', '0');
        } else {
          fOp = c >= 0.04 ? 1 : clamp((c + 0.06) / 0.1, 0, 1);
          yA = CY + FAN_R_IN * s;
          yB = CY + FAN_R_OUT_F * s;
          pad = FAN_HALF_THICK_F * c * c;
          yTop = Math.min(yA, yB) - pad;
          h = Math.max(2, Math.max(yA, yB) + pad - yTop);

          setAttr(front, 'y', f1(yTop));
          setAttr(front, 'height', f1(h));
          setAttr(front, 'fill', c > 0.3 ? 'var(--sk-blue-mid)' : 'var(--sk-blue-line)');
          setAttr(front, 'stroke-width', c > 0.3 ? '3' : '2.8');
          setAttr(front, 'opacity', fOp >= 0.995 ? '1' : f2(fOp));
        }
      }

      // Back blade (drawn behind hub; visible on far side, hidden behind hub center)
      if (back) {
        if (c >= 0.05 || (c < -0.5 && Math.abs(s) < 0.12)) {
          setAttr(back, 'opacity', '0');
        } else {
          bOp = c <= -0.04 ? 1 : clamp((0.05 - c) / 0.09, 0, 1);
          yA = CY + FAN_R_IN * s;
          yB = CY + FAN_R_OUT_B * s;
          pad = FAN_HALF_THICK_B * c * c;
          yTop = Math.min(yA, yB) - pad;
          h = Math.max(2, Math.max(yA, yB) + pad - yTop);

          setAttr(back, 'y', f1(yTop));
          setAttr(back, 'height', f1(h));
          setAttr(back, 'stroke-width', (c < -0.5 && c > -0.85) ? '2.5' : '2.2');
          setAttr(back, 'opacity', bOp >= 0.995 ? '1' : f2(bOp));
        }
      }
    }
  }

  function updateAirflow(els, t) {
    var i, item, u, dx, op;
    for (i = 0; i < els.flows.length; i++) {
      item = els.flows[i];
      if (!item.entry) continue;
      u = posMod(t / item.spec.period + item.spec.phase, 1);
      dx = item.spec.base - item.spec.amp * u;
      op = Math.pow(Math.sin(u * Math.PI), 0.65);

      setAttr(item.entry, 'transform', 'translate(' + f1(dx) + ' 0)');
      setAttr(item.entry, 'opacity', op <= 0.01 ? '0' : f2(op));
    }
  }

  function updateWaves(els, t) {
    var i, entry, u, r, x1, y1, x2, y2, op, sw, d;
    for (i = 0; i < 3; i++) {
      entry = els.waves[i];
      if (!entry) continue;

      u = posMod(t / WAVE_PERIOD + (0.2 + i / 3), 1);
      r = WAVE_R_MIN + WAVE_R_SPAN * u;
      x1 = WAVE_CX + r * WAVE_COS1;
      y1 = WAVE_CY + r * WAVE_SIN1;
      x2 = WAVE_CX + r * WAVE_COS2;
      y2 = WAVE_CY + r * WAVE_SIN2;

      op = u < 0.16
        ? (u / 0.16) * 0.88
        : 0.88 * (1 - (u - 0.16) / 0.84);
      sw = 3.0 - 0.65 * u;
      d = 'M' + f1(x1) + ' ' + f1(y1)
        + ' A' + f1(r) + ' ' + f1(r) + ' 0 0 0 '
        + f1(x2) + ' ' + f1(y2);

      setAttr(entry, 'd', d);
      setAttr(entry, 'stroke', u < 0.6 ? 'var(--sk-blue-mid)' : 'var(--sk-blue-line)');
      setAttr(entry, 'stroke-width', f1(sw));
      setAttr(entry, 'opacity', op <= 0.01 ? '0' : f2(op));
    }
  }

  function updateCable(els, t) {
    if (!els.cablePath) return;
    // Endpoints (854, 516) and (704, 756) remain strictly fixed; free loop breathes quietly
    var s = Math.sin((TWO_PI * t) / CABLE_PERIOD);
    var d = 'M854 516'
      + ' C' + f1(834 + 0.3 * s) + ' ' + f1(500 + 0.2 * s)
      + ', ' + f1(782 + 1.2 * s) + ' ' + f1(504 + 1.0 * s)
      + ', ' + f1(750 + 2.2 * s) + ' ' + f1(528 + 1.4 * s)
      + ' C' + f1(714 + 2.8 * s) + ' ' + f1(554 + 0.8 * s)
      + ', ' + f1(718 + 1.8 * s) + ' 622'
      + ', ' + f1(720 + 0.9 * s) + ' 676'
      + ' C' + f1(722 + 0.2 * s) + ' 728'
      + ', 718 750, 704 756';
    setAttr(els.cablePath, 'd', d);
  }

  function draw(api, t) {
    var els = state.els;
    if (!els) return;

    var time = (typeof t === 'number' && isFinite(t)) ? t : 0;
    state.lastT = time;

    // Constant clockwise rotation viewed from left (drive/shaft) end: front side moves upward (-Y)
    var theta = -OMEGA * time;

    updateScale(els, time, api);
    updateShaft(els, theta, time);
    updateRotor(els, theta);
    updateBearings(els, theta);
    updateFan(els, theta);
    updateAirflow(els, time);
    updateWaves(els, time);
    updateCable(els, time);
  }

  function dispose() {
    removeCreatedRing();
    state.els = null;
    resetState();
  }

  return {
    setup: setup,
    step: step,
    draw: draw,
    dispose: dispose
  };
})());
