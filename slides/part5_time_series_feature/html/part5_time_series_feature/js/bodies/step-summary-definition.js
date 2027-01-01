(function () {
  'use strict';

  const SLIDE_ID = 'step-summary-definition';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Exact teaching trace in m/s² on 0..6 s (from slide text)
  const PROFILE = [
    { t: 0, a: 2 },
    { t: 2, a: 6 },
    { t: 4, a: 6 },
    { t: 6, a: 2 },
  ];

  const RAMP_START = PROFILE[0];
  const RAMP_END = PROFILE[1];
  const T_MIN = PROFILE[0].t;
  const T_MAX = PROFILE[PROFILE.length - 1].t;
  const DELTA_A = RAMP_END.a - RAMP_START.a;
  const DELTA_T = RAMP_END.t - RAMP_START.t;
  const SLOPE = DELTA_A / DELTA_T;

  const Y_TICKS = [0, 2, 4, 6];
  const X_TICKS = [0, 2, 4, 6];
  const GRID_LEVELS = [2, 4, 6];

  // Shared coordinate mapping matching scene.svg exactly
  const PLOT_X0 = 220;
  const PLOT_Y0 = 680;
  const PX_PER_S = 240;     // 0..6 s -> 220..1660
  const PX_PER_UNIT = 46;   // 0..7 m/s² -> 680..358

  const xOf = (tVal) => PLOT_X0 + tVal * PX_PER_S;
  const yOf = (aVal) => PLOT_Y0 - aVal * PX_PER_UNIT;

  const RAMP_X0 = xOf(RAMP_START.t);       // 220
  const RAMP_Y0 = yOf(RAMP_START.a);       // 588
  const RAMP_X1 = xOf(RAMP_END.t);         // 700
  const RAMP_Y1 = yOf(RAMP_END.a);         // 404

  const RAMP_ANGLE_DEG = Math.atan2(RAMP_Y1 - RAMP_Y0, RAMP_X1 - RAMP_X0) * (180 / Math.PI);
  const COOL_ANGLE_DEG = Math.atan2(
    yOf(PROFILE[3].a) - yOf(PROFILE[2].a),
    xOf(PROFILE[3].t) - xOf(PROFILE[2].t)
  ) * (180 / Math.PI);

  // Slope guide endpoints along the ramp (parallel inset)
  const GUIDE_X0 = 232;
  const GUIDE_Y0 = yOf(2.1);
  const GUIDE_X1 = 688;
  const GUIDE_Y1 = yOf(5.9);

  // Badge rest position above ramp (matches SVG transform)
  const BADGE_REST_X = 385;
  const BADGE_REST_Y = 473;

  // Division landing centers for travelling legs and launching badge
  const FLY_V_START = { x: RAMP_X1, y: (RAMP_Y0 + RAMP_Y1) / 2 };
  const FLY_V_CTRL  = { x: 754, y: 473 };
  const FLY_V_END   = { x: 808, y: 540 };

  const FLY_H_START = { x: (RAMP_X0 + RAMP_X1) / 2, y: RAMP_Y0 };
  const FLY_H_CTRL  = { x: 688, y: 640 };
  const FLY_H_END   = { x: 916, y: 540 };

  const BADGE_LAUNCH      = { x: 1096, y: 464 };
  const BADGE_LAUNCH_CTRL = { x: 800, y: 444 };

  // Steady time rate for Steps 1-3 (2/3 process-s per real-s)
  const STEP_SPEED = 2 / 3;
  const STEP1_END_T = 2.25;
  const STEP2_END_T = 4.0;
  const STEP3_END_T = 6.0;

  const STEP1_MOVE_DUR = STEP1_END_T / STEP_SPEED;                   // 3.375 s
  const STEP2_MOVE_DUR = (STEP2_END_T - STEP1_END_T) / STEP_SPEED;   // 2.625 s
  const STEP3_MOVE_DUR = (STEP3_END_T - STEP2_END_T) / STEP_SPEED;   // 3.000 s

  // Step 4 repeating cycle: 6.0 s trace + 2.55 s hold + 0.45 s seamless fade
  const CYCLE_DUR = 9.0;
  const HOLD_START = 6.0;
  const HOLD_END = 8.55;
  const FADE_OUT_END = 8.9;

  // Format exact integer or one decimal place
  function fmt(v) {
    return Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : v.toFixed(1);
  }

  const STR_DELTA_A = fmt(DELTA_A);
  const STR_DELTA_T = fmt(DELTA_T);
  const STR_SLOPE = fmt(SLOPE) + ' m/s³';

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function smoothstep(u) {
    const c = clamp(u, 0, 1);
    return c * c * (3 - 2 * c);
  }

  function easeOutCubic(u) {
    const c = clamp(u, 0, 1);
    return 1 - (1 - c) * (1 - c) * (1 - c);
  }

  function easeInOutCubic(u) {
    const c = clamp(u, 0, 1);
    return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
  }

  function quadBezier(p0, p1, p2, u) {
    const inv = 1 - u;
    return {
      x: inv * inv * p0.x + 2 * inv * u * p1.x + u * u * p2.x,
      y: inv * inv * p0.y + 2 * inv * u * p1.y + u * u * p2.y,
    };
  }

  function aOf(tVal) {
    const tc = clamp(tVal, T_MIN, T_MAX);
    for (let i = 0; i < PROFILE.length - 1; i++) {
      const p0 = PROFILE[i];
      const p1 = PROFILE[i + 1];
      if (tc >= p0.t && tc <= p1.t) {
        const u = (tc - p0.t) / (p1.t - p0.t);
        return p0.a + (p1.a - p0.a) * u;
      }
    }
    return PROFILE[PROFILE.length - 1].a;
  }

  function bogieAngleAt(tVal) {
    const w = 0.14;
    if (tVal <= 2 - w) return RAMP_ANGLE_DEG;
    if (tVal < 2 + w) return lerp(RAMP_ANGLE_DEG, 0, smoothstep((tVal - (2 - w)) / (2 * w)));
    if (tVal <= 4 - w) return 0;
    if (tVal < 4 + w) return lerp(0, COOL_ANGLE_DEG, smoothstep((tVal - (4 - w)) / (2 * w)));
    return COOL_ANGLE_DEG;
  }

  function dampedKick(tau, ampDeg, freq, decay) {
    if (tau <= 0 || tau > 3.5) return 0;
    return ampDeg * Math.sin(tau * freq) * Math.exp(-tau * decay);
  }

  function cabinSwingDeg(t, tSim, stopAge) {
    const breeze = 1.05 * Math.sin(t * 1.48) + 0.35 * Math.sin(t * 2.38 + 0.9);
    const startKick = dampedKick(tSim, 2.8, 5.2, 1.8);
    const crest1Kick = dampedKick(tSim - 2.0, -3.2, 5.5, 2.0);
    const crest2Kick = dampedKick(tSim - 4.0, 3.0, 5.5, 2.0);
    const stopKick = dampedKick(stopAge, -3.4, 5.8, 2.2);
    return clamp(breeze + startKick + crest1Kick + crest2Kick + stopKick, -6.5, 6.5);
  }

  function buildTracePath(tStart, tEnd) {
    if (tEnd <= tStart + 1e-4) return '';
    const pts = [{ t: tStart, a: aOf(tStart) }];
    for (let i = 0; i < PROFILE.length; i++) {
      const p = PROFILE[i];
      if (p.t > tStart + 1e-4 && p.t < tEnd - 1e-4) {
        pts.push(p);
      }
    }
    pts.push({ t: tEnd, a: aOf(tEnd) });
    let d = '';
    for (let i = 0; i < pts.length; i++) {
      d += (i === 0 ? 'M' : 'L') + xOf(pts[i].t).toFixed(1) + ' ' + yOf(pts[i].a).toFixed(1);
      if (i < pts.length - 1) d += ' ';
    }
    return d;
  }

  function makeEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        el.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return el;
  }

  // Write-avoidance helpers to keep DOM mutations minimal
  function setAttr(el, name, val) {
    if (!el) return;
    const s = String(val);
    const key = '__a_' + name;
    if (el[key] !== s) {
      el[key] = s;
      el.setAttribute(name, s);
    }
  }

  function setText(el, val) {
    if (!el) return;
    const s = String(val);
    if (el.__txt !== s) {
      el.__txt = s;
      el.textContent = s;
    }
  }

  function setScaleAbout(el, cx, cy, s) {
    if (Math.abs(s - 1) < 1e-3) {
      setAttr(el, 'transform', '');
    } else {
      setAttr(
        el,
        'transform',
        'translate(' + cx + ' ' + cy + ') scale(' + s.toFixed(3) + ') translate(' + (-cx) + ' ' + (-cy) + ')'
      );
    }
  }

  let refs = null;
  let currentStep = 1;

  function q(slide, suffix) {
    return slide.querySelector('#' + SLIDE_ID + '-' + suffix);
  }

  function buildStaticElements(r) {
    // 1. Horizontal grid lines at a = 2, 4, 6
    r.gridLines.replaceChildren();
    for (let i = 0; i < GRID_LEVELS.length; i++) {
      const y = yOf(GRID_LEVELS[i]);
      r.gridLines.appendChild(
        makeEl('line', {
          x1: xOf(T_MIN),
          y1: y,
          x2: xOf(T_MAX),
          y2: y,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': '2',
          'stroke-dasharray': '6 8',
          opacity: '0.6',
        })
      );
    }

    // 2. Y-axis ticks & labels (0, 2, 4, 6)
    r.yTicks.replaceChildren();
    for (let i = 0; i < Y_TICKS.length; i++) {
      const val = Y_TICKS[i];
      const y = yOf(val);
      r.yTicks.appendChild(
        makeEl('line', {
          x1: PLOT_X0 - 10,
          y1: y,
          x2: PLOT_X0,
          y2: y,
          stroke: 'var(--sk-navy)',
          'stroke-width': '3.5',
          'stroke-linecap': 'round',
        })
      );
      const lbl = makeEl('text', {
        x: PLOT_X0 - 34,
        y: y + 14,
        'text-anchor': 'end',
        'font-family': 'inherit',
        'font-size': '40',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      });
      lbl.textContent = String(val);
      r.yTicks.appendChild(lbl);
    }

    // 3. X-axis ticks & labels (0, 2, 4, 6)
    r.xTicks.replaceChildren();
    for (let i = 0; i < X_TICKS.length; i++) {
      const val = X_TICKS[i];
      const x = xOf(val);
      r.xTicks.appendChild(
        makeEl('line', {
          x1: x,
          y1: PLOT_Y0,
          x2: x,
          y2: PLOT_Y0 + 9,
          stroke: 'var(--sk-navy)',
          'stroke-width': '3.5',
          'stroke-linecap': 'round',
        })
      );
      const lbl = makeEl('text', {
        x: x,
        y: 722,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': '40',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      });
      lbl.textContent = String(val);
      r.xTicks.appendChild(lbl);
    }

    // 4. Phase boundary dots along the profile vertices
    r.phaseMarkers.replaceChildren();
    r.markerDots = [];
    for (let i = 0; i < PROFILE.length; i++) {
      const p = PROFILE[i];
      const isRampBoundary = i <= 1;
      const dot = makeEl('circle', {
        cx: xOf(p.t),
        cy: yOf(p.a),
        r: isRampBoundary ? '7.5' : '6.5',
        fill: isRampBoundary ? 'var(--sk-accent)' : 'var(--sk-card)',
        stroke: isRampBoundary ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
        'stroke-width': '3',
        opacity: '0',
      });
      r.phaseMarkers.appendChild(dot);
      r.markerDots.push(dot);
    }
  }

  function applyFly(el, p0, p1, p2, u, sxEnd, syEnd, peakOpacity) {
    if (u <= 0 || u >= 1) {
      setAttr(el, 'opacity', '0');
      return;
    }
    const e = easeInOutCubic(u);
    const pos = quadBezier(p0, p1, p2, e);
    const sx = lerp(1, sxEnd, e);
    const sy = lerp(1, syEnd, e);
    let op = peakOpacity;
    if (u < 0.14) op *= u / 0.14;
    else if (u > 0.80) op *= (1 - u) / 0.20;
    setAttr(el, 'transform', 'translate(' + pos.x.toFixed(1) + ' ' + pos.y.toFixed(1) + ') scale(' + sx.toFixed(3) + ' ' + sy.toFixed(3) + ')');
    setAttr(el, 'opacity', op.toFixed(3));
  }

  function renderFrame(api, t) {
    if (!refs || !refs.svg) return;

    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const elapsed = Math.max(0, t - stepStarted);
    const step = currentStep;

    // Default visual state values computed purely from (step, elapsed, t)
    let tSim = 0;
    let stopAge = 0;
    let carOpacity = 1;
    let traceOpacity = 1;

    let triFrac = 1;          // 0..1 horizontal expansion of slope triangle
    let triOpacity = 1;
    let labelStartOp = 1;
    let labelEndOp = 1;
    let bracketFrac = 1;      // 0..1 ramp window bracket span
    let bracketOp = 1;

    let divOp = 0;
    let numText = '–';
    let denText = '–';
    let resText = '–';
    let numScale = 1;
    let denScale = 1;
    let resScale = 1;

    let flyVOp = 0;
    let flyVU = -1;
    let flyHOp = 0;
    let flyHU = -1;

    let guideFrac = 0;        // 0..1 drawing progress of orange slope arrow
    let guideOp = 0;
    let guideWidth = 6.5;

    let badgeOp = 0;
    let badgeX = BADGE_REST_X;
    let badgeY = BADGE_REST_Y;
    let badgeRot = RAMP_ANGLE_DEG;
    let badgeScale = 1;

    let endpointPulse = 0;

    if (step === 1) {
      // Climb full ramp (0..2 s) and level smoothly onto hold (2..2.25 s)
      if (elapsed < STEP1_MOVE_DUR) {
        tSim = elapsed * STEP_SPEED;
        stopAge = 0;
      } else {
        tSim = STEP1_END_T;
        stopAge = elapsed - STEP1_MOVE_DUR;
      }

      triFrac = clamp(tSim / RAMP_END.t, 0, 1);
      triOpacity = 1;
      labelStartOp = smoothstep(elapsed / 0.25);
      labelEndOp = clamp((triFrac - 0.80) / 0.20, 0, 1);
      bracketFrac = triFrac;
      bracketOp = triFrac > 0.01 ? (0.88 + 0.12 * Math.sin(t * 2.4)) : 0;

      if (stopAge > 0) {
        endpointPulse = 0.5 + 0.5 * Math.sin(t * 2.2);
      }

      divOp = 0;
    } else if (step === 2) {
      // Continue drawing hold (2.25..4.0 s) while ramp endpoints feed 4 ÷ 2 = –
      if (elapsed < STEP2_MOVE_DUR) {
        tSim = STEP1_END_T + elapsed * STEP_SPEED;
        stopAge = 0;
      } else {
        tSim = STEP2_END_T;
        stopAge = elapsed - STEP2_MOVE_DUR;
      }

      triFrac = 1;
      triOpacity = 1;
      labelStartOp = 1;
      labelEndOp = 1;
      bracketFrac = 1;
      bracketOp = 0.92 + 0.08 * Math.sin(t * 2.2);

      divOp = smoothstep(elapsed / 0.35);

      // Primary leg flights into division
      const vStart = 0.25;
      const vEnd = 1.30;
      const hStart = 1.00;
      const hEnd = 2.15;

      if (elapsed >= vStart && elapsed < vEnd) {
        flyVU = (elapsed - vStart) / (vEnd - vStart);
        flyVOp = 0.95;
        endpointPulse = 1 - Math.abs(flyVU - 0.2) * 2;
      }
      if (elapsed >= hStart && elapsed < hEnd) {
        flyHU = (elapsed - hStart) / (hEnd - hStart);
        flyHOp = 0.95;
      }

      if (elapsed >= vEnd) {
        numText = STR_DELTA_A;
        numScale = 1 + 0.20 * (1 - easeOutCubic((elapsed - vEnd) / 0.36));
      }
      if (elapsed >= hEnd) {
        denText = STR_DELTA_T;
        denScale = 1 + 0.20 * (1 - easeOutCubic((elapsed - hEnd) / 0.36));
      }
      resText = '–';
    } else if (step === 3) {
      // Descend cooling phase (4.0..6.0 s) while worked slope returns to ramp
      if (elapsed < STEP3_MOVE_DUR) {
        tSim = STEP2_END_T + elapsed * STEP_SPEED;
        stopAge = 0;
      } else {
        tSim = STEP3_END_T;
        stopAge = elapsed - STEP3_MOVE_DUR;
      }

      triFrac = 1;
      triOpacity = 1;
      labelStartOp = 1;
      labelEndOp = 1;
      bracketFrac = 1;
      bracketOp = 1;

      divOp = 1;
      numText = STR_DELTA_A;
      denText = STR_DELTA_T;

      const calcTime = 0.45;
      if (elapsed >= calcTime) {
        resText = STR_SLOPE;
        resScale = 1 + 0.12 * (1 - easeOutCubic((elapsed - calcTime) / 0.38));
      }

      // Badge launches from division result (1096, 500) to rest on ramp (497, 412)
      const launchStart = 0.55;
      const launchEnd = 1.95;
      if (elapsed >= launchStart) {
        const bu = clamp((elapsed - launchStart) / (launchEnd - launchStart), 0, 1);
        const be = easeInOutCubic(bu);
        const bPos = quadBezier(
          BADGE_LAUNCH,
          BADGE_LAUNCH_CTRL,
          { x: BADGE_REST_X, y: BADGE_REST_Y },
          be
        );
        badgeX = bPos.x;
        badgeY = bPos.y;
        badgeRot = lerp(0, RAMP_ANGLE_DEG, be);
        badgeScale = lerp(0.94, 1.0, be);
        badgeOp = bu < 0.14 ? bu / 0.14 : 1.0;
      }

      // Slope arrow draws along the ramp
      const gStart = 1.15;
      const gEnd = 2.35;
      if (elapsed >= gStart) {
        guideFrac = easeOutCubic((elapsed - gStart) / (gEnd - gStart));
        guideOp = 1;
        if (elapsed > gEnd) {
          guideWidth = 6.5 + 0.65 * Math.sin((elapsed - gEnd) * 2.1);
        }
      }
    } else {
      // Step 4: Replay all three phases in a seamless 9.0 s cycle (2.55 s hold)
      const cycleIdx = Math.floor(elapsed / CYCLE_DUR);
      const cycleT = elapsed - cycleIdx * CYCLE_DUR;

      if (cycleT < HOLD_START) {
        tSim = cycleT;
        stopAge = 0;
        if (cycleIdx > 0 && cycleT < 0.25) {
          carOpacity = smoothstep(cycleT / 0.25);
        }
      } else if (cycleT < HOLD_END) {
        tSim = T_MAX;
        stopAge = cycleT - HOLD_START;
      } else if (cycleT < FADE_OUT_END) {
        tSim = T_MAX;
        stopAge = cycleT - HOLD_START;
        const f = smoothstep((cycleT - HOLD_END) / (FADE_OUT_END - HOLD_END));
        carOpacity = 1 - f;
        traceOpacity = 1 - f;
      } else {
        tSim = 0;
        stopAge = 0;
        carOpacity = 0;
        traceOpacity = 0;
      }

      triFrac = 1;
      triOpacity = 1;
      labelStartOp = 1;
      labelEndOp = 1;

      divOp = 1;
      numText = STR_DELTA_A;
      denText = STR_DELTA_T;
      resText = STR_SLOPE;

      badgeOp = cycleT < RAMP_END.t ? 0.90 + 0.10 * smoothstep(cycleT / RAMP_END.t) : 1.0;

      if (cycleT < HOLD_END) {
        const rampP = clamp(tSim / RAMP_END.t, 0, 1);
        bracketFrac = rampP;
        bracketOp = rampP > 0.01 ? 1 : 0;
        guideFrac = rampP;
        guideOp = rampP > 0.01 ? 1 : 0;
        if (tSim >= RAMP_END.t) {
          guideWidth = 6.5 + 0.55 * Math.sin(t * 2.0);
        }
      } else {
        const fadeFactor = cycleT < FADE_OUT_END
          ? 1 - smoothstep((cycleT - HOLD_END) / (FADE_OUT_END - HOLD_END))
          : 0;
        bracketFrac = 1;
        bracketOp = lerp(0.28, 1.0, fadeFactor);
        guideFrac = 1;
        guideOp = lerp(0.22, 1.0, fadeFactor);
      }
    }

    // --- 1. Update slope triangle & ramp legs ---
    const xr = lerp(RAMP_X0, RAMP_X1, triFrac);
    const yr = lerp(RAMP_Y0, RAMP_Y1, triFrac);

    if (triFrac <= 0.005) {
      setAttr(refs.triFill, 'opacity', '0');
      setAttr(refs.legHGroup, 'opacity', '0');
      setAttr(refs.legVGroup, 'opacity', '0');
      setAttr(refs.triRightAngle, 'opacity', '0');
    } else {
      setAttr(
        refs.triFill,
        'points',
        RAMP_X0 + ',' + RAMP_Y0 + ' ' + xr.toFixed(1) + ',' + RAMP_Y0 + ' ' + xr.toFixed(1) + ',' + yr.toFixed(1)
      );
      setAttr(refs.triFill, 'opacity', triOpacity.toFixed(3));
      setAttr(refs.triRightAngle, 'opacity', clamp((triFrac - 0.80) / 0.20, 0, 1).toFixed(3));

      setAttr(refs.legHGroup, 'opacity', triOpacity.toFixed(3));
      setAttr(refs.legH, 'x2', xr.toFixed(1));
      setAttr(refs.legHTickR, 'x1', xr.toFixed(1));
      setAttr(refs.legHTickR, 'x2', xr.toFixed(1));
      setAttr(refs.legHLabel, 'opacity', clamp((triFrac - 0.70) / 0.30, 0, 1).toFixed(3));

      setAttr(refs.legVGroup, 'opacity', triFrac > 0.03 ? triOpacity.toFixed(3) : '0');
      setAttr(refs.legV, 'x1', xr.toFixed(1));
      setAttr(refs.legV, 'x2', xr.toFixed(1));
      setAttr(refs.legV, 'y2', yr.toFixed(1));
      setAttr(refs.legVTickB, 'x1', (xr - 10).toFixed(1));
      setAttr(refs.legVTickB, 'x2', (xr + 10).toFixed(1));
      setAttr(refs.legVTickT, 'x1', (xr - 10).toFixed(1));
      setAttr(refs.legVTickT, 'x2', (xr + 10).toFixed(1));
      setAttr(refs.legVTickT, 'y1', yr.toFixed(1));
      setAttr(refs.legVTickT, 'y2', yr.toFixed(1));
      setAttr(refs.legVLabel, 'opacity', clamp((triFrac - 0.76) / 0.24, 0, 1).toFixed(3));
    }

    // --- 2. Update Step start / Step end labels ---
    setAttr(refs.labelStart, 'opacity', labelStartOp.toFixed(3));
    setAttr(refs.labelEnd, 'opacity', labelEndOp.toFixed(3));
    setAttr(refs.ghost, 'opacity', step === 4 ? '1' : '0');
    setAttr(refs.holdPylon, 'opacity', step >= 3 || tSim >= 4 ? '1' : '0');
    setAttr(refs.lastPylon, 'opacity', step === 4 || tSim >= 6 ? '1' : '0');

    // --- 3. Update ramp window bracket along x-axis ---
    const xB = lerp(RAMP_X0, RAMP_X1, bracketFrac);
    if (bracketFrac <= 0.01 || bracketOp <= 0.01) {
      setAttr(refs.rampBracket, 'opacity', '0');
    } else {
      setAttr(
        refs.rampBracketPath,
        'd',
        'M' + RAMP_X0 + ' 670 L' + RAMP_X0 + ' 680 L' + xB.toFixed(1) + ' 680 L' + xB.toFixed(1) + ' 670'
      );
      setAttr(refs.rampBracket, 'opacity', bracketOp.toFixed(3));
    }

    // --- 4. Update division readout ---
    setAttr(refs.division, 'opacity', divOp.toFixed(3));
    setText(refs.divNum, numText);
    setText(refs.divDen, denText);
    setText(refs.divRes, resText);
    setScaleAbout(refs.divNum, 808, 544, numScale);
    setScaleAbout(refs.divDen, 916, 544, denScale);
    setScaleAbout(refs.divRes, 1096, 544, resScale);

    // --- 5. Update flying leg transfers ---
    applyFly(refs.flyV, FLY_V_START, FLY_V_CTRL, FLY_V_END, flyVU, 0.85, 0.28, flyVOp);
    applyFly(refs.flyH, FLY_H_START, FLY_H_CTRL, FLY_H_END, flyHU, 0.12, 0.65, flyHOp);

    // --- 6. Update traces (orange ramp segment + plain navy hold/cooling) ---
    const rampD = buildTracePath(T_MIN, Math.min(tSim, RAMP_END.t));
    if (!rampD || traceOpacity <= 0.01) {
      setAttr(refs.traceRamp, 'opacity', '0');
    } else {
      setAttr(refs.traceRamp, 'd', rampD);
      setAttr(refs.traceRamp, 'opacity', traceOpacity.toFixed(3));
    }

    const plainD = tSim > RAMP_END.t ? buildTracePath(RAMP_END.t, tSim) : '';
    if (!plainD || traceOpacity <= 0.01) {
      setAttr(refs.tracePlain, 'opacity', '0');
    } else {
      setAttr(refs.tracePlain, 'd', plainD);
      setAttr(refs.tracePlain, 'opacity', traceOpacity.toFixed(3));
    }

    // --- 7. Update phase boundary markers ---
    const epPulse = clamp(endpointPulse, 0, 1);
    for (let i = 0; i < refs.markerDots.length; i++) {
      const p = PROFILE[i];
      const dot = refs.markerDots[i];
      const reached = tSim >= p.t - 0.02 || (step === 4 && i <= 1);
      if (i <= 1) {
        setAttr(dot, 'opacity', reached ? '1' : '0');
        setAttr(dot, 'r', (7.5 + 2.2 * epPulse).toFixed(2));
      } else {
        setAttr(dot, 'opacity', reached ? traceOpacity.toFixed(3) : '0');
      }
    }

    // --- 8. Update worked slope guide arrow along the ramp ---
    if (guideFrac <= 0.01 || guideOp <= 0.01) {
      setAttr(refs.slopeGuide, 'opacity', '0');
    } else {
      const gx = lerp(GUIDE_X0, GUIDE_X1, guideFrac);
      const gy = lerp(GUIDE_Y0, GUIDE_Y1, guideFrac);
      setAttr(refs.guideLine, 'x2', gx.toFixed(1));
      setAttr(refs.guideLine, 'y2', gy.toFixed(1));
      setAttr(refs.guideLine, 'stroke-width', guideWidth.toFixed(2));
      setAttr(refs.slopeGuide, 'opacity', guideOp.toFixed(3));
      const arrowOp = clamp((guideFrac - 0.88) / 0.12, 0, 1);
      setAttr(refs.guideArrow, 'opacity', arrowOp.toFixed(3));
    }

    // --- 9. Update returning slope badge ---
    if (badgeOp <= 0.01) {
      setAttr(refs.guideBadge, 'opacity', '0');
    } else {
      setAttr(
        refs.guideBadge,
        'transform',
        'translate(' +
          badgeX.toFixed(1) +
          ' ' +
          badgeY.toFixed(1) +
          ') rotate(' +
          badgeRot.toFixed(2) +
          ') scale(' +
          badgeScale.toFixed(3) +
          ')'
      );
      setAttr(refs.guideBadge, 'opacity', badgeOp.toFixed(3));
    }

    // --- 10. Update cable car (bogie aligned with slope, cabin swinging) ---
    const cx = xOf(tSim);
    const cy = yOf(aOf(tSim));
    const bogieDeg = bogieAngleAt(tSim);
    const swingDeg = cabinSwingDeg(t, tSim, stopAge);

    setAttr(refs.cableCar, 'transform', 'translate(' + cx.toFixed(1) + ' ' + cy.toFixed(1) + ')');
    setAttr(refs.cableCar, 'opacity', carOpacity.toFixed(3));
    setAttr(refs.carBogie, 'transform', 'rotate(' + bogieDeg.toFixed(2) + ')');
    setAttr(refs.carCabin, 'transform', 'rotate(' + swingDeg.toFixed(2) + ')');

    // --- 11. Update bright drawing point ---
    const ptScale = 1 + 0.08 * Math.sin(t * 3.1);
    setAttr(
      refs.tracePoint,
      'transform',
      'translate(' + cx.toFixed(1) + ' ' + cy.toFixed(1) + ') scale(' + ptScale.toFixed(3) + ')'
    );
    setAttr(refs.tracePoint, 'opacity', carOpacity.toFixed(3));
  }

  Scene.register(SLIDE_ID, {
    setup(api) {
      const slide = api.slide;
      const slopeGuide = q(slide, 'slope-guide');
      refs = {
        svg: q(slide, 'svg'),
        gridLines: q(slide, 'grid-lines'),
        yTicks: q(slide, 'y-ticks'),
        xTicks: q(slide, 'x-ticks'),
        phaseMarkers: q(slide, 'phase-markers'),
        triFill: q(slide, 'tri-fill'),
        triRightAngle: q(slide, 'tri-right-angle'),
        legHGroup: q(slide, 'leg-h-group'),
        legH: q(slide, 'leg-h'),
        legHTickR: q(slide, 'leg-h-tick-r'),
        legHLabel: q(slide, 'leg-h-label'),
        legVGroup: q(slide, 'leg-v-group'),
        legV: q(slide, 'leg-v'),
        legVTickB: q(slide, 'leg-v-tick-b'),
        legVTickT: q(slide, 'leg-v-tick-t'),
        legVLabel: q(slide, 'leg-v-label'),
        rampBracket: q(slide, 'ramp-bracket'),
        rampBracketPath: q(slide, 'ramp-bracket-path'),
        labelStart: q(slide, 'label-start'),
        labelEnd: q(slide, 'label-end'),
        ghost: q(slide, 'cable-ghost'),
        holdPylon: q(slide, 'pylon-hold-end'),
        lastPylon: q(slide, 'pylon-end'),
        division: q(slide, 'division'),
        divNum: q(slide, 'div-num'),
        divDen: q(slide, 'div-den'),
        divRes: q(slide, 'div-res'),
        flyV: q(slide, 'fly-v'),
        flyH: q(slide, 'fly-h'),
        tracePlain: q(slide, 'trace-plain'),
        traceRamp: q(slide, 'trace-ramp'),
        slopeGuide: slopeGuide,
        guideLine: q(slide, 'guide-line'),
        guideArrow: slopeGuide ? slopeGuide.querySelector('path') : null,
        guideBadge: q(slide, 'guide-badge'),
        guideText: q(slide, 'guide-text'),
        cableCar: q(slide, 'cable-car'),
        carCabin: q(slide, 'car-cabin'),
        carBogie: q(slide, 'car-bogie'),
        tracePoint: q(slide, 'trace-point'),
        markerDots: [],
      };

      // Populate computed labels from code
      setText(refs.legHLabel, STR_DELTA_T + ' s');
      setText(refs.legVLabel, STR_DELTA_A + ' m/s²');
      setText(refs.guideText, STR_SLOPE);

      buildStaticElements(refs);
      currentStep = 1;
      renderFrame(api, typeof api.stepStarted === 'number' ? api.stepStarted : 0);
    },

    step(n, api) {
      currentStep = clamp(Math.round(n) || 1, 1, 4);
      const tNow = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      renderFrame(api, tNow);
    },

    draw(api, t) {
      renderFrame(api, t);
    },

    dispose() {
      refs = null;
      currentStep = 1;
    },
  });
})();
