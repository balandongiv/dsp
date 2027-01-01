(function () {
  'use strict';

  const SLIDE_ID = 'condition-definition';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const DOCK_DX = -478;
  const SHAFT_CY = 535;
  const SHAFT_R = 10;
  const SHAFT_N = 4;

  const COUP_R = 29;
  const COUP_N = 6;

  const DISC_R = 81;
  const DISC_N = 12;

  const NEW_X0 = 996;
  const NEW_X1 = 1314;
  const NEW_WIN_W = NEW_X1 - NEW_X0;
  const NEW_BASE_Y = 463;
  const NEW_CLIP_TOP = 414;
  const NEW_FRAME_BOT = 516;

  const REF2_X0 = 1474;
  const REF2_X1 = 1792;
  const REF2_BASE_Y = 593;
  const REF2_FRAME_TOP = 540;
  const REF2_CLIP_BOT = 642;

  const T_CYCLE = 8.0;
  const T_SWEEP = 4.8;
  const T_HOLD_END = 7.55;
  const T_FADE_END = 7.85;
  const T_REV = 1.6;
  const T_CABLE_FLOW = 4.0;
  const T_TAG_SWAY = 5.4;
  const T_TAG_HARMONIC = 2.3;

  const SLIDE_DUR_IN = 0.85;
  const SLIDE_DUR_OUT = 0.75;
  const TRAIL_PX = 38;
  const CABLE_SAMPLES = 120;
  const CABLE_PULSES = 4;

  function mod(x, m) {
    return ((x % m) + m) % m;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function easeInOutCubic(u) {
    const t = clamp(u, 0, 1);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function wrapAngle(a) {
    const twoPi = Math.PI * 2;
    let r = ((a + Math.PI) % twoPi + twoPi) % twoPi - Math.PI;
    return r;
  }

  function makeEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, String(attrs[k]));
        }
      }
    }
    return el;
  }

  function parsePolyline(d) {
    if (!d) return [];
    const tokens = d.match(/[MLml]|-?\d+(?:\.\d+)?/g);
    if (!tokens) return [];
    const pts = [];
    let cmd = 'M';
    let i = 0;
    while (i < tokens.length) {
      const tok = tokens[i];
      if (tok === 'M' || tok === 'L' || tok === 'm' || tok === 'l') {
        cmd = tok;
        i += 1;
        continue;
      }
      const x = parseFloat(tok);
      const y = parseFloat(tokens[i + 1]);
      i += 2;
      if (isNaN(x) || isNaN(y)) continue;
      if ((cmd === 'm' || cmd === 'l') && pts.length > 0) {
        const prev = pts[pts.length - 1];
        pts.push({ x: prev.x + x, y: prev.y + y });
      } else {
        pts.push({ x: x, y: y });
      }
      if (cmd === 'm') cmd = 'l';
      if (cmd === 'M') cmd = 'L';
    }
    return pts;
  }

  function sampleYAtX(pts, x) {
    if (pts.length === 0) return 0;
    if (x <= pts[0].x) return pts[0].y;
    const last = pts[pts.length - 1];
    if (x >= last.x) return last.y;
    for (let i = 1; i < pts.length; i += 1) {
      const p1 = pts[i];
      if (x <= p1.x) {
        const p0 = pts[i - 1];
        const dx = p1.x - p0.x;
        if (dx <= 0) return p1.y;
        const f = (x - p0.x) / dx;
        return p0.y + (p1.y - p0.y) * f;
      }
    }
    return last.y;
  }

  function buildTrailPath(pts, xStart, xEnd) {
    if (pts.length < 2 || xEnd - xStart < 0.8) return '';
    const yStart = sampleYAtX(pts, xStart);
    const yEnd = sampleYAtX(pts, xEnd);
    let d = 'M ' + xStart.toFixed(1) + ' ' + yStart.toFixed(1);
    for (let i = 0; i < pts.length; i += 1) {
      const p = pts[i];
      if (p.x > xStart && p.x < xEnd) {
        d += ' L ' + p.x.toFixed(1) + ' ' + p.y.toFixed(1);
      }
    }
    d += ' L ' + xEnd.toFixed(1) + ' ' + yEnd.toFixed(1);
    return d;
  }

  function findBurstPeakXs(pts, baseY, threshold, mergeDist) {
    const peaks = [];
    let best = null;
    let lastActiveX = -Infinity;
    for (let i = 0; i < pts.length; i += 1) {
      const p = pts[i];
      const dev = Math.abs(p.y - baseY);
      if (dev >= threshold) {
        if (!best || p.x - lastActiveX > mergeDist) {
          if (best) peaks.push(best.x);
          best = { x: p.x, dev: dev };
        } else if (dev > best.dev) {
          best.x = p.x;
          best.dev = dev;
        }
        lastActiveX = p.x;
      }
    }
    if (best) peaks.push(best.x);
    return peaks;
  }

  let state = null;

  function setAttrIf(cache, key, el, attr, val) {
    if (!el) return;
    if (cache[key] !== val) {
      cache[key] = val;
      el.setAttribute(attr, val);
    }
  }

  function getCurrentSlideValue(s, t) {
    if (!s) return 0;
    if (s.slideDur <= 0) return s.slideTarget;
    const elapsed = t - s.slideStartTime;
    if (elapsed <= 0) return s.slideStartVal;
    if (elapsed >= s.slideDur) return s.slideTarget;
    const e = easeInOutCubic(elapsed / s.slideDur);
    return s.slideStartVal + (s.slideTarget - s.slideStartVal) * e;
  }

  function cleanupNodes(s) {
    if (!s) return;
    for (let i = 0; i < s.created.length; i += 1) {
      const node = s.created[i];
      if (node && node.parentNode) {
        node.parentNode.removeChild(node);
      }
    }
    s.created.length = 0;
  }

  function restoreOriginals(s) {
    if (!s) return;
    if (s.tagPendulum) s.tagPendulum.removeAttribute('transform');
    if (s.heroTag) s.heroTag.removeAttribute('transform');
    if (s.tagString && s.origTagStringD !== null) {
      s.tagString.setAttribute('d', s.origTagStringD);
    }
    if (s.refStrip2) s.refStrip2.setAttribute('transform', 'translate(0 0)');
    if (s.dockOutline) s.dockOutline.removeAttribute('opacity');
    if (s.ref2AccentFrame) s.ref2AccentFrame.setAttribute('opacity', '0');
    if (s.tagBaselineAccent) s.tagBaselineAccent.setAttribute('opacity', '0');
    if (s.cursorSyncLink) s.cursorSyncLink.setAttribute('opacity', '0');
    if (s.newCursor) s.newCursor.removeAttribute('opacity');
    if (s.ref2Cursor) s.ref2Cursor.setAttribute('opacity', '0');
    if (s.newCursorDot) {
      s.newCursorDot.setAttribute('cx', '1096');
      s.newCursorDot.setAttribute('cy', String(NEW_BASE_Y));
      s.newCursorDot.setAttribute('r', '6');
    }
    if (s.ref2CursorDot) {
      s.ref2CursorDot.setAttribute('cx', '1574');
      s.ref2CursorDot.setAttribute('cy', String(REF2_BASE_Y));
      s.ref2CursorDot.setAttribute('r', '6');
    }
  }

  function updateCylinderMarks(items, theta, r, baseOffset, visCutoff) {
    const step = (Math.PI * 2) / items.length;
    for (let k = 0; k < items.length; k += 1) {
      const item = items[k];
      const a = wrapAngle(theta + k * step + baseOffset);
      const c = Math.cos(a);
      if (c > visCutoff) {
        const yMid = SHAFT_CY + r * Math.sin(a);
        const h = Math.max(1.0, item.baseH * c);
        const yStr = (yMid - h * 0.5).toFixed(2);
        const hStr = h.toFixed(2);
        if (!item.visible) {
          item.visible = true;
          for (let j = 0; j < item.els.length; j += 1) {
            item.els[j].setAttribute('visibility', 'visible');
          }
        }
        if (item.lastY !== yStr || item.lastH !== hStr) {
          item.lastY = yStr;
          item.lastH = hStr;
          for (let j = 0; j < item.els.length; j += 1) {
            item.els[j].setAttribute('y', yStr);
            item.els[j].setAttribute('height', hStr);
          }
        }
      } else if (item.visible) {
        item.visible = false;
        for (let j = 0; j < item.els.length; j += 1) {
          item.els[j].setAttribute('visibility', 'hidden');
        }
      }
    }
  }

  function getCablePoint(cablePts, frac) {
    const f = clamp(frac, 0, 1);
    const maxIdx = cablePts.length - 1;
    const pos = f * maxIdx;
    const i0 = Math.floor(pos);
    const i1 = i0 < maxIdx ? i0 + 1 : maxIdx;
    const alpha = pos - i0;
    const p0 = cablePts[i0];
    const p1 = cablePts[i1];
    return {
      x: p0.x + (p1.x - p0.x) * alpha,
      y: p0.y + (p1.y - p0.y) * alpha
    };
  }

  function renderFrame(s, t) {
    if (!s) return;
    s.lastT = t;
    const c = s.cache;

    // 1. Continuous clockwise shaft, coupling & brake disc rotation (front moves down)
    const theta = Math.PI * 2 * (t / T_REV - s.burst1RevOffset);
    updateCylinderMarks(s.shaftMarks, theta, SHAFT_R, 0, 0.08);
    updateCylinderMarks(s.couplingMarks, theta, COUP_R, Math.PI / COUP_N, 0.12);
    updateCylinderMarks(s.discMarks, theta, DISC_R, 0, 0.08);

    // 2. Gentle tag pendulum sway + inertial lag + flexing string
    const w1 = (Math.PI * 2) / T_TAG_SWAY;
    const w2 = (Math.PI * 2) / T_TAG_HARMONIC;
    const pendDeg = 0.38 * Math.sin(t * w1) + 0.10 * Math.sin(t * w2 + 0.7);
    const heroLagDeg = 0.14 * Math.sin(t * w1 - 0.7);
    const sag = 2.4 * Math.sin(t * w1 - 0.3);

    setAttrIf(
      c,
      'pendTf',
      s.tagPendulum,
      'transform',
      'rotate(' + pendDeg.toFixed(3) + ' 481 464)'
    );
    setAttrIf(
      c,
      'heroTf',
      s.heroTag,
      'transform',
      'rotate(' + heroLagDeg.toFixed(3) + ' 540 518)'
    );
    setAttrIf(
      c,
      'tagStrD',
      s.tagString,
      'd',
      'M 481 464 C 504 ' + (470 + sag).toFixed(2) + ', 520 ' + (500 + sag * 0.65).toFixed(2) + ', 540 518'
    );

    // 3. Steady measurement signal beads flowing along the cable from sensor to new record
    if (s.cablePts.length >= 2) {
      const flowBase = t / T_CABLE_FLOW;
      for (let i = 0; i < s.cablePulses.length; i += 1) {
        const frac = mod(flowBase + i / s.cablePulses.length, 1);
        const pt = getCablePoint(s.cablePts, frac);
        const op = Math.min(smoothstep(0.02, 0.10, frac), 1 - smoothstep(0.88, 0.97, frac));
        const el = s.cablePulses[i];
        setAttrIf(c, 'cpTf' + i, el, 'transform', 'translate(' + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1) + ')');
        setAttrIf(c, 'cpOp' + i, el, 'opacity', op.toFixed(2));
      }
    }

    // 4. Sliding matching reference strip (smooth, jump-free across steps)
    const slideVal = getCurrentSlideValue(s, t);
    const tx = DOCK_DX * slideVal;
    setAttrIf(c, 'ref2Tx', s.refStrip2, 'transform', 'translate(' + tx.toFixed(2) + ' 0)');

    const dockOutlineOp = 1 - smoothstep(0.45, 0.95, slideVal);
    setAttrIf(c, 'dockOp', s.dockOutline, 'opacity', dockOutlineOp.toFixed(3));

    const dockReady = smoothstep(0.75, 1.0, slideVal);
    const baselineAccentOp = Math.max(dockReady, smoothstep(0.20, 0.78, slideVal));
    setAttrIf(c, 'ref2FrameOp', s.ref2AccentFrame, 'opacity', dockReady.toFixed(3));
    setAttrIf(c, 'baseAccOp', s.tagBaselineAccent, 'opacity', baselineAccentOp.toFixed(3));

    // Slide guide chevrons between rack and dock
    const slidingIn = s.slideTarget === 1 && slideVal < 0.995;
    const slidingOut = s.slideTarget === 0 && slideVal > 0.005;
    for (let i = 0; i < s.slideChevrons.length; i += 1) {
      const ch = s.slideChevrons[i];
      if (slidingIn) {
        const wave = 0.30 + 0.70 * Math.max(0, Math.sin(t * 9.5 - i * 1.15));
        setAttrIf(c, 'chCol' + i, ch, 'stroke', 'var(--sk-accent)');
        setAttrIf(c, 'chOp' + i, ch, 'opacity', wave.toFixed(2));
      } else if (slidingOut) {
        setAttrIf(c, 'chCol' + i, ch, 'stroke', 'var(--sk-pale-border)');
        setAttrIf(c, 'chOp' + i, ch, 'opacity', '0.25');
      } else if (slideVal >= 0.995) {
        setAttrIf(c, 'chCol' + i, ch, 'stroke', 'var(--sk-blue-line)');
        setAttrIf(c, 'chOp' + i, ch, 'opacity', '0.38');
      } else {
        setAttrIf(c, 'chCol' + i, ch, 'stroke', 'var(--sk-pale-border)');
        setAttrIf(c, 'chOp' + i, ch, 'opacity', '0.32');
      }
    }

    // 5. Continuous synchronized cursor sweep (8.0 s cycle: 4.8 s sweep + 2.75 s hold + 0.45 s fade reset)
    const phase = mod(t, T_CYCLE);
    let u = 0.006;
    let cursorAlpha = 1.0;
    let inHold = false;

    if (phase <= T_SWEEP) {
      u = 0.006 + (phase / T_SWEEP) * 0.988;
      cursorAlpha = t < 0.18 ? 1.0 : smoothstep(0.0, 0.18, phase);
    } else if (phase <= T_HOLD_END) {
      u = 0.994;
      cursorAlpha = 1.0;
      inHold = true;
    } else if (phase <= T_FADE_END) {
      u = 0.994;
      cursorAlpha = 1 - smoothstep(T_HOLD_END, T_FADE_END, phase);
      inHold = true;
    } else {
      u = 0.006;
      cursorAlpha = 0.0;
    }

    const newX = NEW_X0 + u * NEW_WIN_W;
    const newY = sampleYAtX(s.newPts, newX);
    const newDev = Math.abs(newY - NEW_BASE_Y);
    const newDotR = 6 + 1.6 * smoothstep(14, 30, newDev);

    setAttrIf(c, 'ncOp', s.newCursor, 'opacity', cursorAlpha.toFixed(3));
    const newXStr = newX.toFixed(2);
    setAttrIf(c, 'ncLx1', s.newCursorLine, 'x1', newXStr);
    setAttrIf(c, 'ncLx2', s.newCursorLine, 'x2', newXStr);
    setAttrIf(c, 'ncTick', s.newCursorTick, 'transform', 'translate(' + newXStr + ' ' + (NEW_CLIP_TOP - 2) + ')');
    setAttrIf(c, 'ncDx', s.newCursorDot, 'cx', newXStr);
    setAttrIf(c, 'ncDy', s.newCursorDot, 'cy', newY.toFixed(2));
    setAttrIf(c, 'ncDr', s.newCursorDot, 'r', newDotR.toFixed(2));

    // Trailing highlight on the real new trace curve
    const trailStartNew = Math.max(NEW_X0, newX - TRAIL_PX);
    const trailAlpha = inHold ? cursorAlpha * (1 - smoothstep(T_SWEEP, T_SWEEP + 0.65, phase)) : cursorAlpha;
    if (s.newTrailPath) {
      const showTrail = trailAlpha > 0.01 && newX - trailStartNew > 1;
      const newTrailD = showTrail ? buildTrailPath(s.newPts, trailStartNew, newX) : '';
      setAttrIf(c, 'ntD', s.newTrailPath, 'd', newTrailD);
      setAttrIf(c, 'ntOp', s.newTrailPath, 'opacity', showTrail ? trailAlpha.toFixed(3) : '0');
    }

    // Matching baseline cursor & sync link (appear smoothly when docked)
    const ref2Alpha = cursorAlpha * dockReady;
    const ref2X = REF2_X0 + u * NEW_WIN_W;
    const ref2Y = sampleYAtX(s.ref2Pts, ref2X);
    const ref2Dev = Math.abs(ref2Y - REF2_BASE_Y);
    const ref2DotR = 6 + 1.6 * smoothstep(10, 24, ref2Dev);
    const syncDotR = 4.2 + 1.8 * smoothstep(12, 26, Math.max(newDev, ref2Dev));

    setAttrIf(c, 'rcOp', s.ref2Cursor, 'opacity', ref2Alpha.toFixed(3));
    const ref2XStr = ref2X.toFixed(2);
    setAttrIf(c, 'rcLx1', s.ref2CursorLine, 'x1', ref2XStr);
    setAttrIf(c, 'rcLx2', s.ref2CursorLine, 'x2', ref2XStr);
    setAttrIf(c, 'rcTick', s.ref2CursorTick, 'transform', 'translate(' + ref2XStr + ' ' + (REF2_CLIP_BOT + 2) + ')');
    setAttrIf(c, 'rcDx', s.ref2CursorDot, 'cx', ref2XStr);
    setAttrIf(c, 'rcDy', s.ref2CursorDot, 'cy', ref2Y.toFixed(2));
    setAttrIf(c, 'rcDr', s.ref2CursorDot, 'r', ref2DotR.toFixed(2));

    if (s.ref2TrailPath) {
      const trailStartRef = Math.max(REF2_X0, ref2X - TRAIL_PX);
      const showRefTrail = trailAlpha * dockReady > 0.01 && ref2X - trailStartRef > 1;
      const refTrailD = showRefTrail ? buildTrailPath(s.ref2Pts, trailStartRef, ref2X) : '';
      setAttrIf(c, 'rtD', s.ref2TrailPath, 'd', refTrailD);
      setAttrIf(c, 'rtOp', s.ref2TrailPath, 'opacity', showRefTrail ? (trailAlpha * dockReady).toFixed(3) : '0');
    }

    setAttrIf(c, 'syncOp', s.cursorSyncLink, 'opacity', ref2Alpha.toFixed(3));
    setAttrIf(c, 'syncLx1', s.syncLine, 'x1', newXStr);
    setAttrIf(c, 'syncLx2', s.syncLine, 'x2', newXStr);
    setAttrIf(c, 'syncDtX', s.syncDotTop, 'cx', newXStr);
    setAttrIf(c, 'syncDtR', s.syncDotTop, 'r', syncDotR.toFixed(2));
    setAttrIf(c, 'syncDbX', s.syncDotBot, 'cx', newXStr);
    setAttrIf(c, 'syncDbR', s.syncDotBot, 'r', syncDotR.toFixed(2));

    // 6. Burst alignment ticks stamped in the channel between the two strips as the cursor crosses each burst
    for (let i = 0; i < s.burstTicks.length; i += 1) {
      const bt = s.burstTicks[i];
      const passed = smoothstep(bt.x - 6, bt.x + 2, newX);
      const topOp = passed * cursorAlpha;
      const botOp = topOp * dockReady;
      const isFresh = phase <= T_SWEEP && newX >= bt.x - 4 && newX <= bt.x + 22;
      const strokeCol = isFresh ? 'var(--sk-accent)' : 'var(--sk-blue-band)';
      setAttrIf(c, 'btTopOp' + i, bt.top, 'opacity', topOp.toFixed(3));
      setAttrIf(c, 'btTopCol' + i, bt.top, 'stroke', strokeCol);
      setAttrIf(c, 'btBotOp' + i, bt.bot, 'opacity', botOp.toFixed(3));
      setAttrIf(c, 'btBotCol' + i, bt.bot, 'stroke', strokeCol);
      setAttrIf(c, 'btBrOp' + i, bt.bridge, 'opacity', (botOp * 0.72).toFixed(3));
      setAttrIf(c, 'btBrCol' + i, bt.bridge, 'stroke', strokeCol);
    }
  }

  Scene.register(SLIDE_ID, {
    setup(api) {
      if (state) {
        cleanupNodes(state);
        restoreOriginals(state);
      }

      const root = api && api.slide ? api.slide : document;
      const q = function (id) {
        return root.querySelector('#' + SLIDE_ID + '-' + id);
      };

      const cableGroup = q('cable-group');
      const cableOutline = q('cable-outline');
      const shaftGen = q('shaft-marks-gen');
      const coupGen = q('coupling-marks-gen');
      const discGen = q('disc-marks-gen');
      const tagPendulum = q('tag-pendulum');
      const tagString = q('tag-string');
      const heroTag = q('hero-tag');
      const tagBaselineAccent = q('tag-baseline-accent');
      const dockOutline = q('dock-outline');
      const slideGuides = q('slide-guides');
      const newTracePath = q('new-trace-path');
      const newTraceDynamic = q('new-trace-dynamic');
      const newCursor = q('new-cursor');
      const newCursorDot = q('new-cursor-dot');
      const ref2TracePath = q('ref2-trace-path');
      const ref2TraceDynamic = q('ref2-trace-dynamic');
      const ref2Cursor = q('ref2-cursor');
      const ref2CursorDot = q('ref2-cursor-dot');
      const refStrip2 = q('ref-strip-2');
      const ref2AccentFrame = q('ref2-accent-frame');
      const cursorSyncLink = q('cursor-sync-link');
      const dynamicLayer = q('dynamic-layer');

      const created = [];
      const track = function (el) {
        created.push(el);
        return el;
      };

      // Build rotating shaft surface stripes
      const shaftMarks = [];
      if (shaftGen) {
        for (let k = 0; k < SHAFT_N; k += 1) {
          const isKey = k === 0;
          const rect = track(makeEl('rect', {
            x: 266,
            y: SHAFT_CY - 1,
            width: 216,
            height: isKey ? 2.8 : 1.8,
            rx: 0.9,
            fill: isKey ? 'var(--sk-navy)' : 'var(--sk-blue-band)',
            visibility: 'hidden'
          }));
          shaftGen.appendChild(rect);
          shaftMarks.push({
            els: [rect],
            baseH: isKey ? 2.8 : 1.8,
            visible: false,
            lastY: '',
            lastH: ''
          });
        }
      }

      // Build rotating coupling flange bolt pairs (left & right halves clear of center seam)
      const couplingMarks = [];
      if (coupGen) {
        for (let k = 0; k < COUP_N; k += 1) {
          const boltL = track(makeEl('rect', {
            x: 290,
            y: SHAFT_CY - 3.7,
            width: 9,
            height: 7.4,
            rx: 1.8,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 1.8,
            visibility: 'hidden'
          }));
          const boltR = track(makeEl('rect', {
            x: 309,
            y: SHAFT_CY - 3.7,
            width: 9,
            height: 7.4,
            rx: 1.8,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 1.8,
            visibility: 'hidden'
          }));
          coupGen.appendChild(boltL);
          coupGen.appendChild(boltR);
          couplingMarks.push({
            els: [boltL, boltR],
            baseH: 7.4,
            visible: false,
            lastY: '',
            lastH: ''
          });
        }
      }

      // Build rotating brake disc cooling slots (slot 0 serves as the once-per-rev reference notch)
      const discMarks = [];
      if (discGen) {
        for (let k = 0; k < DISC_N; k += 1) {
          const isIndex = k === 0;
          const slot = track(makeEl('rect', {
            x: 433,
            y: SHAFT_CY - 4,
            width: 14,
            height: 8.5,
            rx: 2.5,
            fill: isIndex ? 'var(--sk-navy)' : 'var(--sk-card)',
            stroke: 'var(--sk-navy)',
            'stroke-width': isIndex ? 1.6 : 1.9,
            visibility: 'hidden'
          }));
          discGen.appendChild(slot);
          discMarks.push({
            els: [slot],
            baseH: 8.5,
            visible: false,
            lastY: '',
            lastH: ''
          });
        }
      }

      // Sample sensor-to-record cable geometry once in setup
      const cablePts = [];
      if (cableOutline && typeof cableOutline.getTotalLength === 'function') {
        const len = cableOutline.getTotalLength();
        for (let i = 0; i <= CABLE_SAMPLES; i += 1) {
          const p = cableOutline.getPointAtLength((i / CABLE_SAMPLES) * len);
          cablePts.push({ x: p.x, y: p.y });
        }
      }

      const cablePulses = [];
      if (cableGroup && cablePts.length >= 2) {
        for (let i = 0; i < CABLE_PULSES; i += 1) {
          const dot = track(makeEl('circle', {
            cx: 0,
            cy: 0,
            r: 4.5,
            fill: 'var(--sk-blue-mid)',
            stroke: 'var(--sk-card)',
            'stroke-width': 1.8,
            opacity: 0
          }));
          cableGroup.appendChild(dot);
          cablePulses.push(dot);
        }
      }

      // Subtle directional slide chevrons inside the rail lane (x = 1336..1366, y = 593)
      const slideChevrons = [];
      if (slideGuides) {
        const cxList = [1366, 1351, 1336];
        for (let i = 0; i < cxList.length; i += 1) {
          const cx = cxList[i];
          const ch = track(makeEl('path', {
            d: 'M ' + (cx + 5) + ' 586 L ' + (cx - 4) + ' 593 L ' + (cx + 5) + ' 600',
            fill: 'none',
            stroke: 'var(--sk-pale-border)',
            'stroke-width': 3.2,
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
            opacity: 0.32
          }));
          slideGuides.appendChild(ch);
          slideChevrons.push(ch);
        }
      }

      // Parse exact trace polylines from the SVG paths
      const newPts = parsePolyline(newTracePath ? newTracePath.getAttribute('d') : '');
      const ref2Pts = parsePolyline(ref2TracePath ? ref2TracePath.getAttribute('d') : '');

      // Sync shaft index notch pass to the first periodic burst in the sweep window
      const peakXs = findBurstPeakXs(newPts, NEW_BASE_Y, 14, 40);
      const burst1U = peakXs.length > 0 ? (peakXs[0] - NEW_X0) / NEW_WIN_W : 0.145;
      const burst1RevOffset = (burst1U * T_SWEEP) / T_REV;

      // Trailing curve highlight paths (sit directly on top of static traces inside clipPath)
      let newTrailPath = null;
      if (newTraceDynamic) {
        newTrailPath = track(makeEl('path', {
          d: '',
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': 4.2,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
          opacity: 0
        }));
        newTraceDynamic.appendChild(newTrailPath);
      }

      let ref2TrailPath = null;
      if (ref2TraceDynamic) {
        ref2TrailPath = track(makeEl('path', {
          d: '',
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': 4.2,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
          opacity: 0
        }));
        ref2TraceDynamic.appendChild(ref2TrailPath);
      }

      // Vertical playhead line and top pointer added behind the existing dot inside new-cursor
      let newCursorLine = null;
      let newCursorTick = null;
      if (newCursor) {
        newCursorLine = track(makeEl('line', {
          x1: NEW_X0,
          y1: NEW_CLIP_TOP,
          x2: NEW_X0,
          y2: NEW_FRAME_BOT,
          stroke: 'var(--sk-accent)',
          'stroke-width': 3,
          'stroke-linecap': 'round'
        }));
        newCursorTick = track(makeEl('polygon', {
          points: '-6,0 6,0 0,8',
          fill: 'var(--sk-accent)',
          transform: 'translate(' + NEW_X0 + ' ' + (NEW_CLIP_TOP - 2) + ')'
        }));
        if (newCursorDot) {
          newCursor.insertBefore(newCursorLine, newCursorDot);
          newCursor.insertBefore(newCursorTick, newCursorDot);
        } else {
          newCursor.appendChild(newCursorLine);
          newCursor.appendChild(newCursorTick);
        }
      }

      // Vertical playhead line and bottom pointer added behind the existing dot inside ref2-cursor
      let ref2CursorLine = null;
      let ref2CursorTick = null;
      if (ref2Cursor) {
        ref2CursorLine = track(makeEl('line', {
          x1: REF2_X0,
          y1: REF2_FRAME_TOP,
          x2: REF2_X0,
          y2: REF2_CLIP_BOT,
          stroke: 'var(--sk-accent)',
          'stroke-width': 3,
          'stroke-linecap': 'round'
        }));
        ref2CursorTick = track(makeEl('polygon', {
          points: '-6,0 6,0 0,-8',
          fill: 'var(--sk-accent)',
          transform: 'translate(' + REF2_X0 + ' ' + (REF2_CLIP_BOT + 2) + ')'
        }));
        if (ref2CursorDot) {
          ref2Cursor.insertBefore(ref2CursorLine, ref2CursorDot);
          ref2Cursor.insertBefore(ref2CursorTick, ref2CursorDot);
        } else {
          ref2Cursor.appendChild(ref2CursorLine);
          ref2Cursor.appendChild(ref2CursorTick);
        }
      }

      // Synchronized connector line & end caps in the gap between new-record and docked ref-strip-2
      let syncLine = null;
      let syncDotTop = null;
      let syncDotBot = null;
      if (cursorSyncLink) {
        syncLine = track(makeEl('line', {
          x1: NEW_X0,
          y1: NEW_FRAME_BOT,
          x2: NEW_X0,
          y2: REF2_FRAME_TOP,
          stroke: 'var(--sk-accent)',
          'stroke-width': 3.5,
          'stroke-dasharray': '5 5',
          'stroke-linecap': 'round'
        }));
        syncDotTop = track(makeEl('circle', {
          cx: NEW_X0,
          cy: NEW_FRAME_BOT,
          r: 4.2,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-card)',
          'stroke-width': 1.8
        }));
        syncDotBot = track(makeEl('circle', {
          cx: NEW_X0,
          cy: REF2_FRAME_TOP,
          r: 4.2,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-card)',
          'stroke-width': 1.8
        }));
        cursorSyncLink.appendChild(syncLine);
        cursorSyncLink.appendChild(syncDotTop);
        cursorSyncLink.appendChild(syncDotBot);
      }

      // Subtle stamped alignment ticks for each periodic burst peak in the gap between records
      const burstTicks = [];
      if (dynamicLayer) {
        for (let i = 0; i < peakXs.length; i += 1) {
          const px = peakXs[i];
          const topTick = track(makeEl('line', {
            x1: px,
            y1: NEW_FRAME_BOT,
            x2: px,
            y2: NEW_FRAME_BOT + 8,
            stroke: 'var(--sk-blue-band)',
            'stroke-width': 2.6,
            'stroke-linecap': 'round',
            opacity: 0
          }));
          const botTick = track(makeEl('line', {
            x1: px,
            y1: REF2_FRAME_TOP - 8,
            x2: px,
            y2: REF2_FRAME_TOP,
            stroke: 'var(--sk-blue-band)',
            'stroke-width': 2.6,
            'stroke-linecap': 'round',
            opacity: 0
          }));
          const bridgeTick = track(makeEl('line', {
            x1: px,
            y1: NEW_FRAME_BOT + 8,
            x2: px,
            y2: REF2_FRAME_TOP - 8,
            stroke: 'var(--sk-blue-band)',
            'stroke-width': 1.8,
            'stroke-dasharray': '2 3',
            'stroke-linecap': 'round',
            opacity: 0
          }));
          dynamicLayer.appendChild(topTick);
          dynamicLayer.appendChild(botTick);
          dynamicLayer.appendChild(bridgeTick);
          burstTicks.push({
            x: px,
            top: topTick,
            bot: botTick,
            bridge: bridgeTick
          });
        }
      }

      state = {
        created: created,
        cache: {},
        curStep: 0,
        lastT: 0,
        slideStartVal: 0,
        slideTarget: 0,
        slideStartTime: 0,
        slideDur: 0,
        shaftMarks: shaftMarks,
        couplingMarks: couplingMarks,
        discMarks: discMarks,
        cablePts: cablePts,
        cablePulses: cablePulses,
        slideChevrons: slideChevrons,
        tagPendulum: tagPendulum,
        tagString: tagString,
        origTagStringD: tagString ? tagString.getAttribute('d') : null,
        heroTag: heroTag,
        tagBaselineAccent: tagBaselineAccent,
        dockOutline: dockOutline,
        refStrip2: refStrip2,
        ref2AccentFrame: ref2AccentFrame,
        newPts: newPts,
        ref2Pts: ref2Pts,
        burst1RevOffset: burst1RevOffset,
        newTrailPath: newTrailPath,
        ref2TrailPath: ref2TrailPath,
        newCursor: newCursor,
        newCursorLine: newCursorLine,
        newCursorTick: newCursorTick,
        newCursorDot: newCursorDot,
        ref2Cursor: ref2Cursor,
        ref2CursorLine: ref2CursorLine,
        ref2CursorTick: ref2CursorTick,
        ref2CursorDot: ref2CursorDot,
        cursorSyncLink: cursorSyncLink,
        syncLine: syncLine,
        syncDotTop: syncDotTop,
        syncDotBot: syncDotBot,
        burstTicks: burstTicks
      };

      renderFrame(state, 0);
    },

    step(n, api) {
      if (!state) return;
      const targetStep = clamp(n | 0, 1, 3);
      const tNow = api && typeof api.stepStarted === 'number' ? api.stepStarted : state.lastT;
      const prevStep = state.curStep;
      const curSlide = getCurrentSlideValue(state, tNow);
      const nextTarget = targetStep >= 2 ? 1 : 0;

      if (prevStep === 0) {
        // Direct initial load (including direct jump to step 2 or 3) starts cleanly in place
        state.slideStartVal = nextTarget;
        state.slideTarget = nextTarget;
        state.slideStartTime = tNow;
        state.slideDur = 0;
      } else if (nextTarget !== state.slideTarget) {
        const dist = Math.abs(nextTarget - curSlide);
        const fullDur = nextTarget === 1 ? SLIDE_DUR_IN : SLIDE_DUR_OUT;
        state.slideStartVal = curSlide;
        state.slideTarget = nextTarget;
        state.slideStartTime = tNow;
        state.slideDur = dist > 0.001 ? Math.max(0.18, fullDur * dist) : 0;
      }

      state.curStep = targetStep;
      renderFrame(state, tNow);
    },

    draw(api, t) {
      if (!state) return;
      if (state.curStep === 0) {
        state.curStep = 1;
      }
      renderFrame(state, typeof t === 'number' ? t : 0);
    },

    dispose() {
      if (state) {
        cleanupNodes(state);
        restoreOriginals(state);
        state = null;
      }
    }
  });
})();
