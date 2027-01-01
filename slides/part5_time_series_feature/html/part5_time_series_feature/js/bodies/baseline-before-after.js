(function () {
  const SLIDE_ID = 'baseline-before-after';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const Y_ZERO = 700;
  const PX_PER_UNIT = 56;
  const X0 = 246;
  const DX = 39;
  const WINCH_X = 382.5;
  const WINCH_Y = 262;
  const DRUM_RADIUS = 12;
  const CHAIN_BASE_CLIP_H = 138;
  const ARROW_X = 568;
  const GUIDE_X1 = 224;
  const RMS_CAP_X = 650;
  const RAFT_RIGHT_X = 540;
  const READOUT_X = { mean: 722, rms: 875, sd: 1040 };
  const BEFORE_VAL_Y = 494;
  const CENTRED_VAL_Y = 718;
  const TICKS = [6, 4, 2, 0, -2];

  const CYCLE_1 = 8.8;
  const CYCLE_2 = 9.2;
  const CYCLE_3 = 8.8;
  const BLEND_DUR = 0.32;

  const xOf = (i) => X0 + i * DX;
  const yOf = (v) => Y_ZERO - v * PX_PER_UNIT;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function clamp01(v) {
    return v <= 0 ? 0 : v >= 1 ? 1 : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeOutCubic(x) {
    const t = clamp01(x);
    return 1 - Math.pow(1 - t, 3);
  }

  function easeInOutCubic(x) {
    const t = clamp01(x);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function easeOutBack(x) {
    const t = clamp01(x);
    const c1 = 1.35;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
  }

  function fmtNum(v, decimals) {
    if (decimals === 0) {
      return String(Math.round(v) + 0);
    }
    return v.toFixed(decimals);
  }

  function fmtMean(v) {
    return Math.abs(v - Math.round(v)) < 1e-6 ? fmtNum(v, 0) : fmtNum(v, 2);
  }

  function fmtTick(v) {
    return v < 0 ? '\u2212' + Math.abs(v) : String(v);
  }

  function calcStats(arr) {
    let sum = 0;
    let sq = 0;
    for (let i = 0; i < arr.length; i++) {
      sum += arr[i];
      sq += arr[i] * arr[i];
    }
    const mean = sum / arr.length;
    const rms = Math.sqrt(sq / arr.length);
    let varSum = 0;
    for (let i = 0; i < arr.length; i++) {
      const dv = arr[i] - mean;
      varSum += dv * dv;
    }
    const sd = Math.sqrt(varSum / arr.length);
    return { mean, rms, sd };
  }

  function el(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return node;
  }

  function evalPolyline(pts, p) {
    const u = clamp01(p);
    if (u <= 0 || pts.length < 2) {
      return { x: pts[0][0], y: pts[0][1], d: '' };
    }
    let total = 0;
    const segs = [];
    for (let i = 1; i < pts.length; i++) {
      const dx = pts[i][0] - pts[i - 1][0];
      const dy = pts[i][1] - pts[i - 1][1];
      const len = Math.hypot(dx, dy);
      segs.push(len);
      total += len;
    }
    const target = total * u;
    let acc = 0;
    let d = 'M' + pts[0][0].toFixed(1) + ' ' + pts[0][1].toFixed(1);
    for (let i = 0; i < segs.length; i++) {
      const len = segs[i];
      if (acc + len >= target || i === segs.length - 1) {
        const f = len > 0 ? clamp01((target - acc) / len) : 1;
        const x = lerp(pts[i][0], pts[i + 1][0], f);
        const y = lerp(pts[i][1], pts[i + 1][1], f);
        d += ' L' + x.toFixed(1) + ' ' + y.toFixed(1);
        return { x, y, d };
      }
      acc += len;
      d += ' L' + pts[i + 1][0].toFixed(1) + ' ' + pts[i + 1][1].toFixed(1);
    }
    const last = pts[pts.length - 1];
    return { x: last[0], y: last[1], d };
  }

  function createPulse(parent, strokeVar, dotVar) {
    const g = el('g', { opacity: '0' });
    const trail = el('path', {
      fill: 'none',
      stroke: strokeVar,
      'stroke-width': '3.5',
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
      'stroke-dasharray': '7 5',
    });
    const dot = el('circle', {
      cx: '0',
      cy: '0',
      r: '7',
      fill: dotVar,
      stroke: 'var(--sk-navy)',
      'stroke-width': '2.5',
    });
    g.appendChild(trail);
    g.appendChild(dot);
    parent.appendChild(g);
    return { g, trail, dot };
  }

  let ready = false;
  let currentStep = 1;
  let hasDrawn = false;
  let cache = null;
  let lastSnap = null;
  let fromSnap = null;

  let D = [];
  let Doff = [];
  let N = 0;
  let sOff = null;
  let sCen = null;
  let yBefore = 0;
  let yCentred = 0;
  let maxDy = 0;
  let sdPx = 0;
  let strOffMean = '';
  let strOffRms = '';
  let strOffSd = '';
  let strCenMean = '';
  let strCenRms = '';
  let strCenSd = '';

  let refs = null;

  const RIPPLE_SPECS = [
    { amp: 8, freq: 1.18, phase: 0.0 },
    { amp: 9, freq: 0.94, phase: 1.7 },
    { amp: 7, freq: 1.29, phase: 3.2 },
    { amp: 8, freq: 0.88, phase: 4.8 },
  ];

  function setAttr(node, name, val) {
    if (!node) return;
    const s = String(val);
    let map = cache.get(node);
    if (!map) {
      map = Object.create(null);
      cache.set(node, map);
    }
    if (map[name] === s) return;
    map[name] = s;
    node.setAttribute(name, s);
  }

  function setText(node, str) {
    if (!node) return;
    if (node.textContent !== str) {
      node.textContent = str;
    }
  }

  function setPulse(pulse, pts, p, op) {
    if (op <= 0.01 || p <= 0) {
      setAttr(pulse.g, 'opacity', '0');
      return;
    }
    const res = evalPolyline(pts, p);
    setAttr(pulse.g, 'opacity', op.toFixed(3));
    setAttr(pulse.trail, 'd', res.d);
    setAttr(pulse.dot, 'cx', res.x.toFixed(1));
    setAttr(pulse.dot, 'cy', res.y.toFixed(1));
  }

  function setRmsBar(rmsVal, op) {
    const h = Math.max(0, Y_ZERO - yOf(rmsVal));
    const top = Y_ZERO - h;
    if (op <= 0.01 || h < 0.8) {
      setAttr(refs.rmsBar, 'opacity', '0');
      setAttr(refs.rmsFace, 'opacity', '0');
      setAttr(refs.rmsCap, 'opacity', '0');
      return;
    }
    setAttr(refs.rmsBar, 'opacity', op.toFixed(3));
    setAttr(refs.rmsBar, 'y', top.toFixed(2));
    setAttr(refs.rmsBar, 'height', h.toFixed(2));
    if (h >= 6) {
      setAttr(refs.rmsFace, 'opacity', op.toFixed(3));
      setAttr(refs.rmsFace, 'y', (top + 2).toFixed(2));
      setAttr(refs.rmsFace, 'height', (h - 4).toFixed(2));
    } else {
      setAttr(refs.rmsFace, 'opacity', '0');
    }
    setAttr(refs.rmsCap, 'opacity', op.toFixed(3));
    setAttr(refs.rmsCap, 'y1', top.toFixed(2));
    setAttr(refs.rmsCap, 'y2', top.toFixed(2));
  }

  function setSpreadLive(progress, guideProgress, op, beadPos, beadOp) {
    if (op <= 0.01 || progress <= 0.005) {
      setAttr(refs.spreadLive, 'opacity', '0');
      setAttr(refs.spreadBead, 'opacity', '0');
      return;
    }
    setAttr(refs.spreadLive, 'opacity', op.toFixed(3));
    const ext = sdPx * progress;
    const upTip = yBefore - ext;
    const dnTip = yBefore + ext;
    const guideRight = lerp(GUIDE_X1, ARROW_X, clamp01(guideProgress));

    setAttr(refs.sdTopGuide, 'y1', upTip.toFixed(2));
    setAttr(refs.sdTopGuide, 'y2', upTip.toFixed(2));
    setAttr(refs.sdTopGuide, 'x2', guideRight.toFixed(1));
    setAttr(refs.sdTopGuide, 'opacity', guideProgress > 0.01 ? '1' : '0');

    setAttr(refs.sdBotGuide, 'y1', dnTip.toFixed(2));
    setAttr(refs.sdBotGuide, 'y2', dnTip.toFixed(2));
    setAttr(refs.sdBotGuide, 'x2', guideRight.toFixed(1));
    setAttr(refs.sdBotGuide, 'opacity', guideProgress > 0.01 ? '1' : '0');

    if (ext < 2) {
      setAttr(refs.sdUpShaft, 'opacity', '0');
      setAttr(refs.sdUpHead, 'opacity', '0');
      setAttr(refs.sdDnShaft, 'opacity', '0');
      setAttr(refs.sdDnHead, 'opacity', '0');
    } else {
      const hs = clamp((ext - 2) / 22, 0, 1);
      const headH = 14.54 * hs;
      const hw = 9 * hs;
      const shaftStop = 7.5 * hs;

      setAttr(refs.sdUpShaft, 'opacity', '1');
      setAttr(refs.sdUpShaft, 'y2', (upTip + shaftStop).toFixed(2));
      setAttr(refs.sdUpHead, 'opacity', '1');
      setAttr(
        refs.sdUpHead,
        'points',
        ARROW_X + ',' + upTip.toFixed(2) + ' ' +
          (ARROW_X - hw).toFixed(2) + ',' + (upTip + headH).toFixed(2) + ' ' +
          (ARROW_X + hw).toFixed(2) + ',' + (upTip + headH).toFixed(2)
      );

      setAttr(refs.sdDnShaft, 'opacity', '1');
      setAttr(refs.sdDnShaft, 'y2', (dnTip - shaftStop).toFixed(2));
      setAttr(refs.sdDnHead, 'opacity', '1');
      setAttr(
        refs.sdDnHead,
        'points',
        ARROW_X + ',' + dnTip.toFixed(2) + ' ' +
          (ARROW_X - hw).toFixed(2) + ',' + (dnTip - headH).toFixed(2) + ' ' +
          (ARROW_X + hw).toFixed(2) + ',' + (dnTip - headH).toFixed(2)
      );
    }

    if (beadOp > 0.01) {
      const bx = lerp(ARROW_X, ARROW_X, 0);
      const byUp = lerp(yBefore, upTip, clamp01(beadPos));
      const byDn = lerp(yBefore, dnTip, clamp01(beadPos));
      setAttr(refs.spreadBead, 'opacity', beadOp.toFixed(3));
      setAttr(refs.spreadBeadUp, 'cx', bx);
      setAttr(refs.spreadBeadUp, 'cy', byUp.toFixed(2));
      setAttr(refs.spreadBeadDn, 'cx', bx);
      setAttr(refs.spreadBeadDn, 'cy', byDn.toFixed(2));
    } else {
      setAttr(refs.spreadBead, 'opacity', '0');
    }
  }

  function updateRig(actualDy) {
    const dyStr = actualDy.toFixed(2);
    setAttr(refs.raftAssembly, 'transform', 'translate(0 ' + dyStr + ')');
    setAttr(refs.chainLinks, 'transform', 'translate(0 ' + dyStr + ')');
    setAttr(refs.chainClipRect, 'height', Math.max(10, CHAIN_BASE_CLIP_H + actualDy).toFixed(2));
    const deg = ((actualDy / DRUM_RADIUS) * 180) / Math.PI;
    setAttr(
      refs.winchDrum,
      'transform',
      'translate(' + WINCH_X + ' ' + WINCH_Y + ') rotate(' + deg.toFixed(2) + ')'
    );
  }

  function updateRipples(t) {
    for (let i = 0; i < refs.ripples.length; i++) {
      const spec = RIPPLE_SPECS[i % RIPPLE_SPECS.length];
      const dx = Math.sin(t * spec.freq + spec.phase) * spec.amp;
      setAttr(refs.ripples[i], 'transform', 'translate(' + dx.toFixed(2) + ' 0)');
    }
  }

  function resetHelpers() {
    for (let i = 0; i < N; i++) {
      setAttr(refs.rmsProjLines[i], 'opacity', '0');
      setAttr(refs.rmsProjDots[i], 'opacity', '0');
      setAttr(refs.dropLines[i], 'opacity', '0');
      setAttr(refs.dropBeads[i], 'opacity', '0');
    }
    setAttr(refs.meanSweep, 'opacity', '0');
    setAttr(refs.splashGroup, 'opacity', '0');
    setAttr(refs.caliperGroup, 'opacity', '0');
    setAttr(refs.alignBead, 'opacity', '0');
    setAttr(refs.rmsPulseRing, 'opacity', '0');
    setAttr(refs.spreadBead, 'opacity', '0');
    setAttr(refs.pulseMean.g, 'opacity', '0');
    setAttr(refs.pulseRms.g, 'opacity', '0');
    setAttr(refs.pulseSd.g, 'opacity', '0');
    setAttr(refs.rmsGhost, 'stroke-width', '2.5');
  }

  function setup(api) {
    ready = false;
    hasDrawn = false;
    fromSnap = null;
    lastSnap = null;
    currentStep = 1;
    cache = new WeakMap();

    if (typeof Signals === 'undefined' || !Signals.D || !Signals.Doffset || !Signals.D.length) {
      return;
    }

    const slide = api && api.slide;
    if (!slide) return;
    const q = (id) => slide.querySelector('#' + SLIDE_ID + '-' + id);

    const svg = slide.querySelector('svg');
    const ticksGroup = q('ticks');
    const chainLinks = q('chain-links');
    const stemsGhostGroup = q('stems-ghost');
    const stemsLiveGroup = q('stems-live');
    const spreadGhost = q('spread-ghost');
    const equalPill = q('equal-pill');
    const readoutCentred = q('readout-centred');
    const readoutBefore = q('readout-before');
    const ghostBefore = q('ghost-before');
    const raftAssembly = q('raft-assembly');
    const rmsGroup = q('rms-group');
    const readouts = q('readouts');
    const waterRipples = q('water-ripples');

    if (
      !svg || !ticksGroup || !chainLinks || !stemsGhostGroup || !stemsLiveGroup ||
      !raftAssembly || !rmsGroup || !readouts || !ghostBefore
    ) {
      return;
    }

    D = Signals.D;
    Doff = Signals.Doffset;
    N = D.length;
    sOff = calcStats(Doff);
    sCen = calcStats(D);

    yBefore = yOf(sOff.mean);
    yCentred = yOf(sCen.mean);
    maxDy = yCentred - yBefore;
    sdPx = sCen.sd * PX_PER_UNIT;

    strOffMean = fmtMean(sOff.mean);
    strOffRms = fmtNum(sOff.rms, 2);
    strOffSd = fmtNum(sOff.sd, 2);
    strCenMean = fmtMean(sCen.mean);
    strCenRms = fmtNum(sCen.rms, 2);
    strCenSd = fmtNum(sCen.sd, 2);

    // Ensure orange equality pill sits BEHIND the centred readout text
    if (equalPill && readoutCentred && readoutCentred.parentNode) {
      readoutCentred.parentNode.insertBefore(equalPill, readoutCentred);
    }

    // Clear and populate Y-axis ticks
    ticksGroup.textContent = '';
    for (let i = 0; i < TICKS.length; i++) {
      const v = TICKS[i];
      const ty = yOf(v);
      ticksGroup.appendChild(
        el('line', {
          x1: '176',
          y1: ty.toFixed(1),
          x2: '190',
          y2: ty.toFixed(1),
          stroke: 'var(--sk-navy)',
          'stroke-width': v === 0 ? '4' : '3.5',
          'stroke-linecap': 'round',
        })
      );
      const txt = el('text', {
        x: '164',
        y: (ty + 14).toFixed(1),
        'font-family': 'inherit',
        'font-size': '40',
        'font-weight': '650',
        'text-anchor': 'end',
        fill: 'var(--sk-navy)',
      });
      txt.textContent = fmtTick(v);
      ticksGroup.appendChild(txt);
    }

    // Clear and populate hoist chain links (interlocking flat ovals & pins)
    chainLinks.textContent = '';
    const pitch = 14;
    for (let idx = 0, ly = 0; ly <= 476; idx++, ly += pitch) {
      if (idx % 2 === 0) {
        chainLinks.appendChild(
          el('rect', {
            x: '415',
            y: (ly - 9).toFixed(1),
            width: '13',
            height: '18',
            rx: '6.5',
            fill: 'none',
            stroke: 'var(--sk-navy)',
            'stroke-width': '3.2',
          })
        );
      } else {
        chainLinks.appendChild(
          el('rect', {
            x: '419.2',
            y: (ly - 9).toFixed(1),
            width: '4.6',
            height: '18',
            rx: '2.3',
            fill: 'var(--sk-pale-strong)',
            stroke: 'var(--sk-navy)',
            'stroke-width': '2.4',
          })
        );
      }
    }

    // Align static ghost spread arrows precisely to computed data stats
    if (spreadGhost) {
      const gTop = yOf(sOff.mean + sOff.sd);
      const gBot = yOf(sOff.mean - sOff.sd);
      const gLines = spreadGhost.querySelectorAll('line');
      const gPolys = spreadGhost.querySelectorAll('polygon');
      if (gLines.length >= 4) {
        gLines[0].setAttribute('y1', gTop.toFixed(2));
        gLines[0].setAttribute('y2', gTop.toFixed(2));
        gLines[1].setAttribute('y1', gBot.toFixed(2));
        gLines[1].setAttribute('y2', gBot.toFixed(2));
        gLines[2].setAttribute('y1', (gTop + 4.5).toFixed(2));
        gLines[2].setAttribute('y2', (gBot - 4.5).toFixed(2));
        gLines[3].setAttribute('y1', yBefore.toFixed(2));
        gLines[3].setAttribute('y2', yBefore.toFixed(2));
      }
      if (gPolys.length >= 2) {
        gPolys[0].setAttribute(
          'points',
          ARROW_X + ',' + gTop.toFixed(2) + ' ' +
            (ARROW_X - 8) + ',' + (gTop + 13.54).toFixed(2) + ' ' +
            (ARROW_X + 8) + ',' + (gTop + 13.54).toFixed(2)
        );
        gPolys[1].setAttribute(
          'points',
          ARROW_X + ',' + gBot.toFixed(2) + ' ' +
            (ARROW_X - 8) + ',' + (gBot - 13.54).toFixed(2) + ' ' +
            (ARROW_X + 8) + ',' + (gBot - 13.54).toFixed(2)
        );
      }
    }

    // Build ghost stems (pinned at Before height v=4)
    stemsGhostGroup.textContent = '';
    const ghostLines = [];
    const ghostDots = [];
    for (let i = 0; i < N; i++) {
      const sx = xOf(i);
      const sy = yOf(Doff[i]);
      const ln = el('line', {
        x1: sx,
        y1: yBefore.toFixed(2),
        x2: sx,
        y2: sy.toFixed(2),
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '4',
        'stroke-dasharray': '6 4',
        'stroke-linecap': 'round',
      });
      const dt = el('circle', {
        cx: sx,
        cy: sy.toFixed(2),
        r: '7.5',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '3',
      });
      stemsGhostGroup.appendChild(ln);
      stemsGhostGroup.appendChild(dt);
      ghostLines.push(ln);
      ghostDots.push(dt);
    }

    // Build live stems (travel inside raftAssembly)
    stemsLiveGroup.textContent = '';
    const liveLines = [];
    const liveDots = [];
    for (let i = 0; i < N; i++) {
      const sx = xOf(i);
      const sy = yOf(Doff[i]);
      const ln = el('line', {
        x1: sx,
        y1: yBefore.toFixed(2),
        x2: sx,
        y2: sy.toFixed(2),
        stroke: 'var(--sk-navy)',
        'stroke-width': '4.5',
        'stroke-linecap': 'round',
      });
      const dt = el('circle', {
        cx: sx,
        cy: sy.toFixed(2),
        r: '8.5',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3',
      });
      stemsLiveGroup.appendChild(ln);
      stemsLiveGroup.appendChild(dt);
      liveLines.push(ln);
      liveDots.push(dt);
    }

    // Remove previous helper overlays if setup is re-run
    const oldHelpers = svg.querySelectorAll('[data-bba-helper="1"]');
    for (let i = 0; i < oldHelpers.length; i++) {
      oldHelpers[i].parentNode.removeChild(oldHelpers[i]);
    }

    // Behind-raft overlay: RMS zero-line projections, drop trails, splash arcs
    const backOverlay = el('g', { 'data-bba-helper': '1' });
    const rmsProjLines = [];
    const rmsProjDots = [];
    const dropLines = [];
    const dropBeads = [];

    for (let i = 0; i < N; i++) {
      const sx = xOf(i);
      const syOff = yOf(Doff[i]);
      const pLine = el('line', {
        x1: sx,
        y1: syOff.toFixed(2),
        x2: sx,
        y2: Y_ZERO,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.5',
        'stroke-dasharray': '5 5',
        'stroke-linecap': 'round',
        opacity: '0',
      });
      const pDot = el('circle', {
        cx: sx,
        cy: Y_ZERO,
        r: '5',
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.5',
        opacity: '0',
      });
      backOverlay.appendChild(pLine);
      backOverlay.appendChild(pDot);
      rmsProjLines.push(pLine);
      rmsProjDots.push(pDot);

      const dLine = el('line', {
        x1: sx,
        y1: syOff.toFixed(2),
        x2: sx,
        y2: syOff.toFixed(2),
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2.8',
        'stroke-dasharray': '6 5',
        'stroke-linecap': 'round',
        opacity: '0',
      });
      const dBead = el('circle', {
        cx: sx,
        cy: syOff.toFixed(2),
        r: '6',
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2',
        opacity: '0',
      });
      backOverlay.appendChild(dLine);
      backOverlay.appendChild(dBead);
      dropLines.push(dLine);
      dropBeads.push(dBead);
    }

    const splashGroup = el('g', { opacity: '0' });
    const splashL = el('path', {
      d: 'M218 700 Q209 690 198 700',
      fill: 'none',
      stroke: 'var(--sk-blue-line)',
      'stroke-width': '3',
      'stroke-linecap': 'round',
    });
    const splashR = el('path', {
      d: 'M546 700 Q555 690 566 700',
      fill: 'none',
      stroke: 'var(--sk-blue-line)',
      'stroke-width': '3',
      'stroke-linecap': 'round',
    });
    splashGroup.appendChild(splashL);
    splashGroup.appendChild(splashR);
    backOverlay.appendChild(splashGroup);

    svg.insertBefore(backOverlay, raftAssembly);

    // Front-of-raft overlay: mean sweep, live spread beads, travelling caliper, pulses
    const frontOverlay = el('g', { 'data-bba-helper': '1' });

    const meanSweep = el('line', {
      x1: '224',
      y1: yBefore.toFixed(2),
      x2: '224',
      y2: yBefore.toFixed(2),
      stroke: 'var(--sk-accent)',
      'stroke-width': '5',
      'stroke-linecap': 'round',
      opacity: '0',
    });
    frontOverlay.appendChild(meanSweep);

    // Subtle travelling beads on live spread arrows (Step 1 hold)
    const spreadBead = el('g', { opacity: '0' });
    const spreadBeadUp = el('circle', {
      cx: ARROW_X,
      cy: yBefore.toFixed(2),
      r: '5.5',
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': '2',
    });
    const spreadBeadDn = el('circle', {
      cx: ARROW_X,
      cy: yBefore.toFixed(2),
      r: '5.5',
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': '2',
    });
    spreadBead.appendChild(spreadBeadUp);
    spreadBead.appendChild(spreadBeadDn);
    frontOverlay.appendChild(spreadBead);

    // Travelling caliper bracket (Step 3 proof of constant ±1.58 length)
    const caliperGroup = el('g', { opacity: '0', transform: 'translate(0 0)' });
    const calTop = yOf(sOff.mean + sOff.sd);
    const calBot = yOf(sOff.mean - sOff.sd);
    const calPathD =
      'M552 ' + calTop.toFixed(2) + ' H584 ' +
      'M568 ' + calTop.toFixed(2) + ' V' + calBot.toFixed(2) + ' ' +
      'M552 ' + calBot.toFixed(2) + ' H584 ' +
      'M559 ' + yBefore.toFixed(2) + ' H577';
    const calHalo = el('path', {
      d: calPathD,
      fill: 'none',
      stroke: 'var(--sk-card)',
      'stroke-width': '9',
      'stroke-linecap': 'round',
    });
    const calStroke = el('path', {
      d: calPathD,
      fill: 'none',
      stroke: 'var(--sk-navy)',
      'stroke-width': '4.5',
      'stroke-linecap': 'round',
    });
    caliperGroup.appendChild(calHalo);
    caliperGroup.appendChild(calStroke);
    frontOverlay.appendChild(caliperGroup);

    // RMS comparison highlight ring (Step 1 hold)
    const rmsPulseRing = el('rect', {
      x: '598',
      y: yOf(sOff.rms).toFixed(2),
      width: '50',
      height: (Y_ZERO - yOf(sOff.rms)).toFixed(2),
      rx: '6',
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '3.5',
      opacity: '0',
    });
    frontOverlay.appendChild(rmsPulseRing);

    // Travelling orange bead along align-guide (y = yOf(sd))
    const alignBead = el('circle', {
      cx: '568',
      cy: yOf(sCen.sd).toFixed(2),
      r: '5.5',
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': '2',
      opacity: '0',
    });
    frontOverlay.appendChild(alignBead);

    // Travelling measurement pulses to readout values
    const pulseMean = createPulse(frontOverlay, 'var(--sk-accent)', 'var(--sk-accent)');
    const pulseRms = createPulse(frontOverlay, 'var(--sk-accent)', 'var(--sk-accent)');
    const pulseSd = createPulse(frontOverlay, 'var(--sk-accent)', 'var(--sk-accent)');

    svg.appendChild(frontOverlay);

    // Sync exact data-computed coordinates on static SVG references
    const rmsGhost = q('rms-ghost');
    const alignGuide = q('align-guide');
    if (rmsGhost) {
      const yOffRms = yOf(sOff.rms);
      rmsGhost.setAttribute('y', yOffRms.toFixed(2));
      rmsGhost.setAttribute('height', (Y_ZERO - yOffRms).toFixed(2));
    }
    if (alignGuide) {
      const ySd = yOf(sCen.sd);
      alignGuide.setAttribute('y1', ySd.toFixed(2));
      alignGuide.setAttribute('y2', ySd.toFixed(2));
    }

    const ripples = waterRipples ? Array.prototype.slice.call(waterRipples.querySelectorAll('path')) : [];

    refs = {
      chainClipRect: q('chain-clip-rect'),
      winchDrum: q('winch-drum'),
      chainLinks,
      ghostBefore,
      raftAssembly,
      spreadLive: q('spread-live'),
      sdTopGuide: q('sd-top-guide'),
      sdBotGuide: q('sd-bot-guide'),
      sdUpShaft: q('sd-up-shaft'),
      sdUpHead: q('sd-up-head'),
      sdDnShaft: q('sd-dn-shaft'),
      sdDnHead: q('sd-dn-head'),
      rmsGhost,
      rmsBar: q('rms-bar'),
      rmsFace: q('rms-face'),
      rmsCap: q('rms-cap'),
      alignGuide,
      equalPill,
      readoutBefore,
      readoutCentred,
      valBeforeMean: q('val-before-mean'),
      valBeforeRms: q('val-before-rms'),
      valBeforeSd: q('val-before-sd'),
      valCentredMean: q('val-centred-mean'),
      valCentredRms: q('val-centred-rms'),
      valCentredSd: q('val-centred-sd'),
      ripples,
      ghostLines,
      ghostDots,
      liveLines,
      liveDots,
      rmsProjLines,
      rmsProjDots,
      dropLines,
      dropBeads,
      splashGroup,
      splashL,
      splashR,
      meanSweep,
      spreadBead,
      spreadBeadUp,
      spreadBeadDn,
      caliperGroup,
      calStroke,
      rmsPulseRing,
      alignBead,
      pulseMean,
      pulseRms,
      pulseSd,
    };

    // Initial clean state (data appears right at t >= 0.05s in step 1)
    setAttr(refs.ghostBefore, 'opacity', '0');
    setAttr(refs.rmsGhost, 'opacity', '0');
    setAttr(refs.alignGuide, 'opacity', '0');
    setAttr(refs.equalPill, 'opacity', '0');
    setText(refs.valBeforeMean, '\u2013');
    setText(refs.valBeforeRms, '\u2013');
    setText(refs.valBeforeSd, '\u2013');
    setText(refs.valCentredMean, '\u2013');
    setText(refs.valCentredRms, '\u2013');
    setText(refs.valCentredSd, '\u2013');
    ready = true;
  }

  function step(n) {
    const next = clamp(Math.round(n || 1), 1, 3);
    if (hasDrawn && lastSnap && next !== currentStep) {
      fromSnap = Object.assign({}, lastSnap);
    } else if (!hasDrawn) {
      fromSnap = null;
    }
    currentStep = next;
  }

  function draw(api, t) {
    if (!ready || !refs) return;

    const started = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const u = Math.max(0, t - started);
    const blend = fromSnap && u < BLEND_DUR ? easeOutCubic(u / BLEND_DUR) : 1;

    updateRipples(t);
    resetHelpers();

    let actualDy = 0;
    let rmsVal = 0;
    let rmsOp = 0;
    let sdProg = 0;
    let sdGuideProg = 0;
    let sdOp = 0;
    let ghostOp = 0;
    let rmsGhostOp = 0;
    let alignP = 0;
    let alignOp = 0;
    let pillOp = 0;
    let bmText = '\u2013';
    let brText = '\u2013';
    let bsText = '\u2013';
    let bmOp = 1;
    let brOp = 1;
    let bsOp = 1;
    let cmText = '\u2013';
    let crText = '\u2013';
    let csText = '\u2013';
    let cmOp = 1;
    let crOp = 1;
    let csOp = 1;

    if (currentStep === 1) {
      const tc = u % CYCLE_1;
      const sway = Math.sin(t * 1.85) * 1.1;
      actualDy = sway;

      // Retract smoothly over 8.35..8.80 for seamless zero-jump looping
      const retP = tc > 8.35 ? easeInOutCubic((tc - 8.35) / 0.45) : 0;
      const retMul = 1 - retP;

      // 1) Stems 1..8 feed in left-to-right (0.05..2.15 s)
      const sdDevPulse = tc >= 4.20 && tc <= 4.95 ? (tc - 4.20) / 0.75 : -1;
      for (let i = 0; i < N; i++) {
        const sStart = 0.05 + i * 0.24;
        const raw = clamp01((tc - sStart) / 0.36);
        const lenP = raw * retMul;
        const sx = xOf(i);
        const targetY = yOf(Doff[i]);

        if (lenP <= 0.005) {
          setAttr(refs.liveLines[i], 'opacity', '0');
          setAttr(refs.liveDots[i], 'opacity', '0');
        } else {
          const grown = raw < 1 ? easeOutBack(raw) : 1;
          const drawF = grown * retMul;
          const endY = yBefore + (targetY - yBefore) * drawF;
          const isActiveNew = tc >= sStart && tc < sStart + 0.32 && tc < 2.25;

          let devBump = 0;
          if (sdDevPulse >= 0) {
            const dIdx = Math.abs(sdDevPulse * N - (i + 0.5));
            devBump = dIdx < 1.1 ? 1 - dIdx / 1.1 : 0;
          }

          setAttr(refs.liveLines[i], 'opacity', clamp01(retMul * 1.4).toFixed(3));
          setAttr(refs.liveLines[i], 'y1', yBefore.toFixed(2));
          setAttr(refs.liveLines[i], 'y2', endY.toFixed(2));
          setAttr(refs.liveLines[i], 'stroke', isActiveNew ? 'var(--sk-accent)' : devBump > 0.3 ? 'var(--sk-blue-mid)' : 'var(--sk-navy)');
          setAttr(refs.liveLines[i], 'stroke-width', (4.5 + devBump * 2.5).toFixed(2));

          setAttr(refs.liveDots[i], 'opacity', clamp01(retMul * 1.4).toFixed(3));
          setAttr(refs.liveDots[i], 'cy', endY.toFixed(2));
          setAttr(refs.liveDots[i], 'r', (8.5 * Math.min(1, lenP * 2.4) + devBump * 1.8).toFixed(2));
          setAttr(refs.liveDots[i], 'fill', isActiveNew ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
        }
      }

      // 2) Mean = 4 sweep & pulse (2.15..2.75 s)
      if (tc >= 2.15 && tc < 2.75) {
        const mp = easeOutCubic((tc - 2.15) / 0.32);
        const mFade = tc > 2.55 ? 1 - clamp01((tc - 2.55) / 0.2) : 1;
        setAttr(refs.meanSweep, 'opacity', mFade.toFixed(3));
        setAttr(refs.meanSweep, 'x2', lerp(224, RAFT_RIGHT_X, mp).toFixed(1));
      }
      if (tc >= 2.25 && tc < 2.75) {
        const pp = easeInOutCubic((tc - 2.25) / 0.32);
        const pf = tc > 2.58 ? 1 - clamp01((tc - 2.58) / 0.17) : 1;
        setPulse(
          refs.pulseMean,
          [
            [RAFT_RIGHT_X, yBefore + sway],
            [666, yBefore + sway],
            [READOUT_X.mean, BEFORE_VAL_Y],
          ],
          pp,
          pf
        );
      }
      if (tc >= 2.45 && tc < 8.75) {
        bmText = strOffMean;
        bmOp = retMul;
      }

      // 3) RMS = 4.30 measured from zero line (2.75..4.15 s)
      const projFadeOut = tc >= 4.15 ? 1 - clamp01((tc - 4.15) / 0.4) : 1;
      if (tc >= 2.75 && projFadeOut > 0.01) {
        for (let i = 0; i < N; i++) {
          const pStart = 2.75 + i * 0.07;
          const pr = easeOutCubic((tc - pStart) / 0.28);
          if (pr <= 0.01) continue;
          const sy = yOf(Doff[i]) + sway;
          const endY = lerp(sy, Y_ZERO, pr);
          setAttr(refs.rmsProjLines[i], 'opacity', (0.78 * projFadeOut).toFixed(3));
          setAttr(refs.rmsProjLines[i], 'y1', sy.toFixed(2));
          setAttr(refs.rmsProjLines[i], 'y2', endY.toFixed(2));
          if (pr > 0.85) {
            setAttr(refs.rmsProjDots[i], 'opacity', (projFadeOut * clamp01((pr - 0.85) / 0.15)).toFixed(3));
          }
        }
      }

      if (tc >= 3.05) {
        const barP = easeOutCubic((tc - 3.05) / 0.85);
        rmsVal = sOff.rms * barP * retMul;
        rmsOp = retMul;
      }

      if (tc >= 3.72 && tc < 4.22) {
        const rp = easeInOutCubic((tc - 3.72) / 0.34);
        const rf = tc > 4.06 ? 1 - clamp01((tc - 4.06) / 0.16) : 1;
        const capY = yOf(sOff.rms);
        setPulse(
          refs.pulseRms,
          [
            [RMS_CAP_X, capY],
            [RMS_CAP_X, 542],
            [READOUT_X.rms, 542],
            [READOUT_X.rms, BEFORE_VAL_Y + 26],
          ],
          rp,
          rf
        );
      }
      if (tc >= 3.98 && tc < 8.75) {
        brText = strOffRms;
        brOp = retMul;
      }

      // 4) SD = 1.58 spread arrows expand from raft centerline (4.25..5.35 s)
      if (tc >= 4.25) {
        const sp = easeOutCubic((tc - 4.25) / 0.78);
        sdProg = sp * retMul;
        sdGuideProg = easeOutCubic((tc - 4.4) / 0.55);
        sdOp = retMul;
      }

      if (tc >= 4.92 && tc < 5.42) {
        const dp = easeInOutCubic((tc - 4.92) / 0.34);
        const df = tc > 5.26 ? 1 - clamp01((tc - 5.26) / 0.16) : 1;
        const botY = yBefore + sdPx + sway;
        setPulse(
          refs.pulseSd,
          [
            [ARROW_X, botY],
            [READOUT_X.sd, botY],
            [READOUT_X.sd, BEFORE_VAL_Y + 26],
          ],
          dp,
          df
        );
      }
      if (tc >= 5.15 && tc < 8.75) {
        bsText = strOffSd;
        bsOp = retMul;
      }

      // Subtle living comparison pulse during 3.0s hold (5.35..8.35 s)
      let beadPos = 0;
      let beadOp = 0;
      if (tc >= 5.75 && tc < 6.75) {
        const hp = (tc - 5.75) / 1.0;
        setAttr(refs.rmsPulseRing, 'opacity', Math.sin(hp * Math.PI).toFixed(3));
      } else if (tc >= 6.95 && tc < 8.05) {
        beadPos = (tc - 6.95) / 1.1;
        beadOp = Math.sin(beadPos * Math.PI);
      }
      setSpreadLive(sdProg, sdGuideProg, sdOp, beadPos, beadOp);
    } else if (currentStep === 2) {
      const firstCycle = u < CYCLE_2;
      const tc = u % CYCLE_2;

      ghostOp = firstCycle ? easeOutCubic(tc / 0.45) : 1;
      rmsGhostOp = ghostOp;

      // Before row and ghost stems stay completely visible
      bmText = strOffMean;
      brText = strOffRms;
      bsText = strOffSd;
      for (let i = 0; i < N; i++) {
        setAttr(refs.ghostLines[i], 'stroke', 'var(--sk-pale-border)');
        setAttr(refs.ghostLines[i], 'stroke-width', '4');
        setAttr(refs.ghostDots[i], 'r', '7.5');
        setAttr(refs.ghostDots[i], 'fill', 'var(--sk-card)');
        setAttr(refs.ghostDots[i], 'stroke', 'var(--sk-blue-line)');
        setAttr(refs.ghostDots[i], 'opacity', '1');
        setAttr(refs.ghostLines[i], 'opacity', '1');
      }

      // Lower (0.45..3.25), hold at 0 (3.25..7.85), hoist back up (7.85..9.20)
      let p = 0;
      let bounce = 0;
      let bob = 0;
      let outFade = 1;

      if (tc < 0.45) {
        p = 0;
        bob = Math.sin(t * 1.85) * 1.0;
      } else if (tc < 3.25) {
        p = easeInOutCubic((tc - 0.45) / 2.8);
      } else if (tc < 7.85) {
        p = 1;
        const dtL = tc - 3.25;
        if (dtL < 0.85) {
          bounce = Math.exp(-5.8 * dtL) * Math.sin(dtL * 15) * 7.5;
          const sp = dtL / 0.85;
          const sOp = (1 - sp) * 0.9;
          const dxS = sp * 26;
          setAttr(refs.splashGroup, 'opacity', sOp.toFixed(3));
          setAttr(refs.splashL, 'd', 'M' + (218 - dxS * 0.4).toFixed(1) + ' 700 Q' + (208 - dxS * 0.7).toFixed(1) + ' ' + (689 + sp * 7).toFixed(1) + ' ' + (198 - dxS * 0.4).toFixed(1) + ' 700');
          setAttr(refs.splashR, 'd', 'M' + (546 + dxS * 0.4).toFixed(1) + ' 700 Q' + (556 + dxS * 0.7).toFixed(1) + ' ' + (689 + sp * 7).toFixed(1) + ' ' + (566 + dxS * 0.4).toFixed(1) + ' 700');
        }
        bob = Math.sin(t * 1.7) * 1.4;
      } else {
        const hp = easeInOutCubic((tc - 7.85) / 1.35);
        p = 1 - hp;
        outFade = 1 - clamp01((tc - 7.85) / 0.4);
      }

      const mu = sOff.mean * (1 - p);
      actualDy = p * maxDy + bounce + bob;
      rmsVal = Math.sqrt(mu * mu + sCen.sd * sCen.sd);
      rmsOp = 1;
      sdProg = 1;
      sdGuideProg = 1;
      sdOp = 1;

      // Live stems stay mounted on raft while active drop beads travel down in sequence
      for (let i = 0; i < N; i++) {
        const sx = xOf(i);
        const syOff = yOf(Doff[i]);
        const dStart = 0.45 + i * 0.22;
        const bp = clamp01((tc - dStart) / 0.55);
        const isDropping = tc >= dStart && tc < dStart + 0.55 && tc < 3.5;

        setAttr(refs.liveLines[i], 'opacity', '1');
        setAttr(refs.liveLines[i], 'y1', yBefore.toFixed(2));
        setAttr(refs.liveLines[i], 'y2', syOff.toFixed(2));
        setAttr(refs.liveLines[i], 'stroke', isDropping ? 'var(--sk-accent)' : 'var(--sk-navy)');
        setAttr(refs.liveLines[i], 'stroke-width', isDropping ? '5.5' : '4.5');

        setAttr(refs.liveDots[i], 'opacity', '1');
        setAttr(refs.liveDots[i], 'cy', syOff.toFixed(2));
        setAttr(refs.liveDots[i], 'r', isDropping ? '9.8' : '8.5');
        setAttr(refs.liveDots[i], 'fill', isDropping ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');

        if (tc >= dStart && outFade > 0.01 && actualDy > 2) {
          const baseOp = tc < 3.4 ? 0.65 : 0.34;
          setAttr(refs.dropLines[i], 'opacity', (baseOp * outFade).toFixed(3));
          setAttr(refs.dropLines[i], 'y1', syOff.toFixed(2));
          setAttr(refs.dropLines[i], 'y2', (syOff + actualDy).toFixed(2));
          setAttr(refs.dropLines[i], 'stroke', isDropping ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)');
          if (isDropping) {
            const by = syOff + actualDy * easeOutCubic(bp);
            setAttr(refs.dropBeads[i], 'opacity', Math.sin(bp * Math.PI).toFixed(3));
            setAttr(refs.dropBeads[i], 'cx', sx);
            setAttr(refs.dropBeads[i], 'cy', by.toFixed(2));
            setAttr(refs.dropBeads[i], 'fill', 'var(--sk-accent)');
          }
        }
      }

      // Centred values return sequentially once raft arrives at zero
      if (tc >= 3.30 && tc < 3.74) {
        const pp = easeInOutCubic((tc - 3.30) / 0.32);
        const pf = tc > 3.60 ? 1 - clamp01((tc - 3.60) / 0.14) : 1;
        setPulse(
          refs.pulseMean,
          [
            [RAFT_RIGHT_X, Y_ZERO],
            [READOUT_X.mean, Y_ZERO],
            [READOUT_X.mean, CENTRED_VAL_Y - 12],
          ],
          pp,
          pf
        );
      }
      if (tc >= 3.55 && tc < 8.3) {
        cmText = strCenMean;
        cmOp = outFade;
      }

      if (tc >= 3.70 && tc < 4.18) {
        const pp = easeInOutCubic((tc - 3.70) / 0.32);
        const pf = tc > 4.04 ? 1 - clamp01((tc - 4.04) / 0.14) : 1;
        const ySd = yOf(sCen.sd);
        setPulse(
          refs.pulseRms,
          [
            [RMS_CAP_X, ySd],
            [READOUT_X.rms, ySd],
            [READOUT_X.rms, CENTRED_VAL_Y - 34],
          ],
          pp,
          pf
        );
      }
      if (tc >= 3.95 && tc < 8.3) {
        crText = strCenRms;
        crOp = outFade;
      }

      if (tc >= 4.05 && tc < 8.3) {
        alignP = easeOutCubic((tc - 4.05) / 0.42);
        alignOp = outFade;
      }
      if (tc >= 4.18 && tc < 4.66) {
        const pp = easeInOutCubic((tc - 4.18) / 0.34);
        const pf = tc > 4.52 ? 1 - clamp01((tc - 4.52) / 0.14) : 1;
        const ySd = yOf(sCen.sd);
        setPulse(
          refs.pulseSd,
          [
            [ARROW_X, ySd],
            [READOUT_X.sd, ySd],
            [READOUT_X.sd, CENTRED_VAL_Y - 34],
          ],
          pp,
          pf
        );
      }
      if (tc >= 4.42 && tc < 8.3) {
        csText = strCenSd;
        csOp = outFade;
        pillOp = easeOutCubic((tc - 4.42) / 0.28) * outFade;
      }

      // Gentle alive pulse sliding along orange align guide during 3.2s hold
      if (tc >= 4.95 && tc < 7.75) {
        const ap = (Math.sin((tc - 4.95) * 2.4) + 1) * 0.5;
        setAttr(refs.alignBead, 'opacity', '0.92');
        setAttr(refs.alignBead, 'cx', lerp(568, 648, ap).toFixed(1));
        setAttr(refs.alignBead, 'cy', yOf(sCen.sd).toFixed(2));
      }

      setSpreadLive(sdProg, sdGuideProg, sdOp, 0, 0);
    } else {
      // Step 3: Both windows replay together & sliding caliper proves equal ±1.58 spread
      const tc = u % CYCLE_3;
      const bob = Math.sin(t * 1.7) * 1.35;

      actualDy = maxDy + bob;
      rmsVal = sCen.rms;
      rmsOp = 1;
      sdProg = 1;
      sdGuideProg = 1;
      sdOp = 1;
      ghostOp = 1;
      rmsGhostOp = 1;
      alignP = 1;
      alignOp = 1;
      pillOp = 1;

      bmText = strOffMean;
      brText = strOffRms;
      bsText = strOffSd;
      cmText = strCenMean;
      crText = strCenRms;
      csText = strCenSd;

      // 1) Synchronized lockstep replay across both frames (0.00..2.25 s)
      const replayEndFade = tc >= 8.25 ? 1 - clamp01((tc - 8.25) / 0.55) : 1;
      for (let i = 0; i < N; i++) {
        const beatCenter = 0.12 + i * 0.26;
        const dist = Math.abs((tc - beatCenter) / 0.26);
        const act = tc < 2.45 && dist < 1 ? Math.cos(dist * Math.PI * 0.5) : 0;

        // Ghost stem & dot (Before frame at v=4)
        setAttr(refs.ghostLines[i], 'opacity', (0.72 + act * 0.28).toFixed(3));
        setAttr(refs.ghostLines[i], 'stroke', act > 0.25 ? 'var(--sk-blue-mid)' : 'var(--sk-pale-border)');
        setAttr(refs.ghostLines[i], 'stroke-width', (4 + act * 2).toFixed(2));
        setAttr(refs.ghostDots[i], 'opacity', '1');
        setAttr(refs.ghostDots[i], 'r', (7.5 + act * 2.2).toFixed(2));
        setAttr(refs.ghostDots[i], 'fill', act > 0.25 ? 'var(--sk-blue-mid)' : 'var(--sk-card)');
        setAttr(refs.ghostDots[i], 'stroke', act > 0.25 ? 'var(--sk-navy)' : 'var(--sk-blue-line)');

        // Live stem & dot (Centred frame at v=0)
        const syOff = yOf(Doff[i]);
        setAttr(refs.liveLines[i], 'opacity', '1');
        setAttr(refs.liveLines[i], 'y1', yBefore.toFixed(2));
        setAttr(refs.liveLines[i], 'y2', syOff.toFixed(2));
        setAttr(refs.liveLines[i], 'stroke', act > 0.25 ? 'var(--sk-blue-band)' : 'var(--sk-navy)');
        setAttr(refs.liveLines[i], 'stroke-width', (4.5 + act * 2.2).toFixed(2));
        setAttr(refs.liveDots[i], 'opacity', '1');
        setAttr(refs.liveDots[i], 'cy', syOff.toFixed(2));
        setAttr(refs.liveDots[i], 'r', (8.5 + act * 2.2).toFixed(2));
        setAttr(refs.liveDots[i], 'fill', 'var(--sk-blue-mid)');

        // Connecting vertical drop trail & travelling bead (Δ = -4 on every sample)
        const baseTrailOp = 0.28 * replayEndFade;
        const trailOp = Math.max(baseTrailOp, act * 0.85);
        setAttr(refs.dropLines[i], 'opacity', trailOp.toFixed(3));
        setAttr(refs.dropLines[i], 'y1', syOff.toFixed(2));
        setAttr(refs.dropLines[i], 'y2', (syOff + actualDy).toFixed(2));
        setAttr(refs.dropLines[i], 'stroke', act > 0.25 ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)');

        if (act > 0.08) {
          const bp = clamp01((tc - (beatCenter - 0.22)) / 0.44);
          setAttr(refs.dropBeads[i], 'opacity', act.toFixed(3));
          setAttr(refs.dropBeads[i], 'cx', xOf(i));
          setAttr(refs.dropBeads[i], 'cy', (syOff + actualDy * bp).toFixed(2));
          setAttr(refs.dropBeads[i], 'fill', 'var(--sk-blue-mid)');
        }
      }

      // 2) Sliding caliper proof: constant ±1.58 arrow moves from Before down to Centred (2.25..4.95 s)
      if (tc >= 2.25 && tc < 4.95) {
        let calOp = 1;
        if (tc < 2.5) calOp = easeOutCubic((tc - 2.25) / 0.25);
        else if (tc > 4.55) calOp = 1 - easeOutCubic((tc - 4.55) / 0.4);

        const moveP = tc < 2.5 ? 0 : tc < 3.6 ? easeInOutCubic((tc - 2.5) / 1.1) : 1;
        const calDy = moveP * (maxDy + bob);
        const landFlash = tc >= 3.6 && tc < 4.0 ? Math.sin(((tc - 3.6) / 0.4) * Math.PI) : 0;

        setAttr(refs.caliperGroup, 'opacity', calOp.toFixed(3));
        setAttr(refs.caliperGroup, 'transform', 'translate(0 ' + calDy.toFixed(2) + ')');
        setAttr(refs.calStroke, 'stroke-width', (4.5 + landFlash * 2.0).toFixed(2));
        setAttr(refs.calStroke, 'stroke', landFlash > 0.2 ? 'var(--sk-blue-mid)' : 'var(--sk-navy)');
      }

      // 3) Soft ghost-RMS outline contrast pulse (3.95..4.95 s)
      if (tc >= 3.95 && tc < 4.95) {
        const gp = Math.sin(clamp01((tc - 3.95) / 1.0) * Math.PI);
        setAttr(refs.rmsGhost, 'stroke-width', (2.5 + gp * 1.8).toFixed(2));
      }

      // Continuous subtle bead travelling along orange align-guide linking +SD to RMS bar cap
      const beadT = tc >= 3.6 && tc < 4.35
        ? clamp01((tc - 3.6) / 0.55)
        : (Math.sin(t * 2.25) + 1) * 0.5;
      setAttr(refs.alignBead, 'opacity', '0.94');
      setAttr(refs.alignBead, 'cx', lerp(568, 648, beadT).toFixed(1));
      setAttr(refs.alignBead, 'cy', yOf(sCen.sd).toFixed(2));

      setSpreadLive(sdProg, sdGuideProg, sdOp, 0, 0);
    }

    // Smooth cross-step blend only for the first 0.32s after jumping mid-animation
    if (blend < 1 && fromSnap) {
      actualDy = lerp(fromSnap.actualDy, actualDy, blend);
      rmsVal = lerp(fromSnap.rmsVal, rmsVal, blend);
      rmsOp = lerp(fromSnap.rmsOp, rmsOp, blend);
      ghostOp = lerp(fromSnap.ghostOp, ghostOp, blend);
      rmsGhostOp = lerp(fromSnap.rmsGhostOp, rmsGhostOp, blend);
      alignP = lerp(fromSnap.alignP, alignP, blend);
      alignOp = lerp(fromSnap.alignOp, alignOp, blend);
      pillOp = lerp(fromSnap.pillOp, pillOp, blend);
      sdProg = lerp(fromSnap.sdProg, sdProg, blend);
      sdGuideProg = lerp(fromSnap.sdGuideProg, sdGuideProg, blend);
      sdOp = lerp(fromSnap.sdOp, sdOp, blend);
      setSpreadLive(sdProg, sdGuideProg, sdOp, 0, 0);
    }

    updateRig(actualDy);
    setRmsBar(rmsVal, rmsOp);
    setAttr(refs.ghostBefore, 'opacity', ghostOp.toFixed(3));
    setAttr(refs.rmsGhost, 'opacity', rmsGhostOp.toFixed(3));
    setAttr(refs.equalPill, 'opacity', pillOp.toFixed(3));

    if (alignOp <= 0.01 || alignP <= 0.01) {
      setAttr(refs.alignGuide, 'opacity', '0');
    } else {
      setAttr(refs.alignGuide, 'opacity', alignOp.toFixed(3));
      setAttr(refs.alignGuide, 'x2', lerp(564, 652, alignP).toFixed(1));
    }

    setText(refs.valBeforeMean, bmText);
    setAttr(refs.valBeforeMean, 'opacity', bmOp.toFixed(3));
    setText(refs.valBeforeRms, brText);
    setAttr(refs.valBeforeRms, 'opacity', brOp.toFixed(3));
    setText(refs.valBeforeSd, bsText);
    setAttr(refs.valBeforeSd, 'opacity', bsOp.toFixed(3));

    setText(refs.valCentredMean, cmText);
    setAttr(refs.valCentredMean, 'opacity', cmOp.toFixed(3));
    setText(refs.valCentredRms, crText);
    setAttr(refs.valCentredRms, 'opacity', crOp.toFixed(3));
    setText(refs.valCentredSd, csText);
    setAttr(refs.valCentredSd, 'opacity', csOp.toFixed(3));

    lastSnap = {
      actualDy,
      rmsVal,
      rmsOp,
      ghostOp,
      rmsGhostOp,
      alignP,
      alignOp,
      pillOp,
      sdProg,
      sdGuideProg,
      sdOp,
    };
    hasDrawn = true;
  }

  function dispose() {
    ready = false;
    hasDrawn = false;
    refs = null;
    cache = null;
    lastSnap = null;
    fromSnap = null;
  }

  Scene.register(SLIDE_ID, { setup, step, draw, dispose });
})();
