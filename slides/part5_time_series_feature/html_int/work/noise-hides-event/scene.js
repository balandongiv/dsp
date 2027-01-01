Scene.register('noise-hides-event', {
  _s: null,

  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#noise-hides-event-' + id);

    for (const id of ['fog-back', 'fog-mid', 'fog-front']) {
      q(id).style.willChange = 'transform';
    }

    // Exact slide geometry aligned to scene.svg
    const X0 = 312;
    const DX = 88;
    const SCALE = 38; // px per m/s² (±1.5 -> ±57 px)
    const Y1_ZERO = 351;
    const Y2_ZERO = 495;
    const Y3_ZERO = 678;

    // Assigned teaching arrays (m/s²); sample 4 is index 3
    const EVENT_IDX = 3;
    const CLEAN = [0, 0, 0, 1, 0, 0, 0, 0];
    const BG = [-0.9, 0.8, -1.1, -0.6, 1.0, -0.8, 0.9, -1.0];
    // Calculated point-by-point combination
    const NOISY = CLEAN.map((c, i) => Math.round((c + BG[i]) * 100) / 100);

    const xOf = (i) => X0 + i * DX;
    const yOf1 = (v) => Y1_ZERO - v * SCALE;
    const yOf2 = (v) => Y2_ZERO - v * SCALE;
    const yOf3 = (v) => Y3_ZERO - v * SCALE;

    const fmtVal = (v, forceDec) => {
      const r = Math.round(v * 100) / 100;
      if (r === 0) return '0';
      const sign = r < 0 ? '\u2212' : '';
      const abs = Math.abs(r);
      const num = forceDec ? abs.toFixed(1) : (Number.isInteger(abs) ? String(abs) : abs.toFixed(1));
      return sign + num;
    };

    const el = (tag, attrs, parent) => {
      const node = document.createElementNS(NS, tag);
      if (attrs) {
        const keys = Object.keys(attrs);
        for (let i = 0; i < keys.length; i++) {
          node.setAttribute(keys[i], String(attrs[keys[i]]));
        }
      }
      if (parent) parent.appendChild(node);
      return node;
    };

    const clear = (node) => {
      while (node && node.firstChild) node.removeChild(node.firstChild);
    };

    const gAlign = q('align-guides');
    const gClean = q('clean-stems');
    const gBg = q('bg-stems');
    const gDrops = q('bg-drops');
    const gOverlay = q('noisy-overlay');
    const gNoisy = q('noisy-stems');
    const gBgVals = q('bg-values');
    const gNoisyVals = q('noisy-values');

    clear(gAlign);
    clear(gClean);
    clear(gBg);
    clear(gDrops);
    clear(gOverlay);
    clear(gNoisy);
    clear(gBgVals);
    clear(gNoisyVals);

    // 1. Subtle inter-lane vertical alignment guides for non-event indices
    const alignLines = [];
    for (let i = 0; i < 8; i++) {
      if (i === EVENT_IDX) {
        alignLines.push(null);
        continue;
      }
      const x = xOf(i);
      const line = el('line', {
        x1: x, y1: 408, x2: x, y2: 621,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
        'stroke-dasharray': '5 7',
        'stroke-linecap': 'round',
        opacity: 0.45,
      }, gAlign);
      alignLines.push(line);
    }

    // 2. Lane 1: Clean stems (0 everywhere except 1 m/s² orange pulse at sample 4)
    const cleanItems = [];
    let cleanBeacon = null;
    for (let i = 0; i < 8; i++) {
      const x = xOf(i);
      // Permanent faint zero anchor ring
      el('circle', {
        cx: x, cy: Y1_ZERO, r: 3.5,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
      }, gClean);

      const g = el('g', { opacity: 0 }, gClean);
      let line = null;
      let dot = null;
      if (i === EVENT_IDX) {
        cleanBeacon = el('circle', {
          cx: x, cy: yOf1(CLEAN[i]), r: 12,
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': 2.5,
          opacity: 0,
        }, g);
        el('line', {
          x1: x - 8, y1: Y1_ZERO, x2: x + 8, y2: Y1_ZERO,
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
          'stroke-linecap': 'round',
        }, g);
        line = el('line', {
          x1: x, y1: Y1_ZERO, x2: x, y2: Y1_ZERO,
          stroke: 'var(--sk-accent)',
          'stroke-width': 6.5,
          'stroke-linecap': 'round',
        }, g);
        dot = el('circle', {
          cx: x, cy: Y1_ZERO, r: 9,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
        }, g);
      } else {
        dot = el('circle', {
          cx: x, cy: yOf1(CLEAN[i]), r: 7,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }, g);
      }
      cleanItems.push({ g, line, dot, x });
    }

    // 3. Lane 2: Background stems
    const bgItems = [];
    for (let i = 0; i < 8; i++) {
      const x = xOf(i);
      const isEv = i === EVENT_IDX;
      el('circle', {
        cx: x, cy: Y2_ZERO, r: 3.5,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
      }, gBg);

      const g = el('g', { opacity: 0 }, gBg);
      const line = el('line', {
        x1: x, y1: Y2_ZERO, x2: x, y2: Y2_ZERO,
        stroke: isEv ? 'var(--sk-blue-band)' : 'var(--sk-blue-line)',
        'stroke-width': isEv ? 6 : 5,
        'stroke-linecap': 'round',
      }, g);
      const dot = el('circle', {
        cx: x, cy: Y2_ZERO, r: isEv ? 8 : 7.5,
        fill: isEv ? 'var(--sk-blue-band)' : 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': isEv ? 3 : 2.5,
      }, g);
      bgItems.push({ g, line, dot, x });
    }

    // 4. Traveling background drop vectors (tail at local y=0, signed exact length)
    const dropItems = [];
    for (let i = 0; i < 8; i++) {
      const x = xOf(i);
      const isEv = i === EVENT_IDX;
      const dv = -BG[i] * SCALE; // downward on screen is +y
      const dir = dv >= 0 ? 1 : -1;
      const g = el('g', {
        transform: 'translate(' + x + ' ' + Y2_ZERO + ')',
        opacity: 0,
      }, gDrops);

      // Tail crossbar & hollow anchor ring separating from Lane 2 zero
      el('line', {
        x1: -7, y1: 0, x2: 7, y2: 0,
        stroke: isEv ? 'var(--sk-blue-band)' : 'var(--sk-blue-line)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round',
      }, g);
      // Shaft ending cleanly inside arrowhead base
      el('line', {
        x1: 0, y1: 0, x2: 0, y2: (dv - dir * 9).toFixed(1),
        stroke: isEv ? 'var(--sk-blue-band)' : 'var(--sk-blue-line)',
        'stroke-width': isEv ? 6 : 5,
        'stroke-linecap': 'round',
      }, g);
      // Signed arrowhead pointing toward the resulting level
      const tipY = dv.toFixed(1);
      const baseY = (dv - dir * 11.5).toFixed(1);
      el('polygon', {
        points: '0,' + tipY + ' -7,' + baseY + ' 7,' + baseY,
        fill: isEv ? 'var(--sk-blue-band)' : 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2,
        'stroke-linejoin': 'round',
      }, g);
      el('circle', {
        cx: 0, cy: 0, r: 4,
        fill: 'var(--sk-card)',
        stroke: isEv ? 'var(--sk-blue-band)' : 'var(--sk-blue-line)',
        'stroke-width': 2,
      }, g);

      dropItems.push({ g, x });
    }

    // 5. Lane 3 Sample-4 cancellation overlay (dashed +1.0 ghost + offset −0.6 downward arrow)
    const ex = xOf(EVENT_IDX);
    const yGhostTop = yOf3(CLEAN[EVENT_IDX]); // 640.0
    const yResTop = yOf3(NOISY[EVENT_IDX]);   // 662.8

    const gGhost = el('g', { opacity: 0 }, gOverlay);
    el('line', {
      x1: ex, y1: Y3_ZERO, x2: ex, y2: yGhostTop,
      stroke: 'var(--sk-accent)',
      'stroke-width': 3.5,
      'stroke-dasharray': '5 5',
      'stroke-linecap': 'round',
    }, gGhost);
    el('line', {
      x1: ex - 10, y1: yGhostTop, x2: ex + 10, y2: yGhostTop,
      stroke: 'var(--sk-accent)',
      'stroke-width': 2.5,
      'stroke-linecap': 'round',
    }, gGhost);
    el('circle', {
      cx: ex, cy: yGhostTop, r: 7.5,
      fill: 'var(--sk-accent-soft)',
      stroke: 'var(--sk-accent)',
      'stroke-width': 2.5,
      'stroke-dasharray': '3 3',
    }, gGhost);

    const gCancel = el('g', { opacity: 0 }, gOverlay);
    // Soft flat wash showing the height canceled from +1.0 down to +0.4
    el('rect', {
      x: ex - 6, y: yGhostTop, width: 12, height: (yResTop - yGhostTop).toFixed(1),
      fill: 'var(--sk-accent-soft)',
      rx: 2,
    }, gCancel);
    // Thin reference dashes extending right to offset subtraction arrow
    el('line', {
      x1: ex + 10, y1: yGhostTop, x2: ex + 20, y2: yGhostTop,
      stroke: 'var(--sk-accent)',
      'stroke-width': 2,
      'stroke-dasharray': '3 3',
    }, gCancel);
    el('line', {
      x1: ex + 8, y1: yResTop, x2: ex + 20, y2: yResTop,
      stroke: 'var(--sk-blue-band)',
      'stroke-width': 2,
    }, gCancel);
    // Offset downward cancellation arrow (1.0 -> 0.4)
    el('line', {
      x1: ex + 15, y1: yGhostTop + 1, x2: ex + 15, y2: yResTop - 8.5,
      stroke: 'var(--sk-blue-band)',
      'stroke-width': 3.5,
      'stroke-linecap': 'round',
    }, gCancel);
    el('polygon', {
      points: (ex + 15) + ',' + (yResTop - 0.5).toFixed(1) + ' ' +
              (ex + 9.5) + ',' + (yResTop - 9.5).toFixed(1) + ' ' +
              (ex + 20.5) + ',' + (yResTop - 9.5).toFixed(1),
      fill: 'var(--sk-blue-band)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 1.5,
      'stroke-linejoin': 'round',
    }, gCancel);

    // 6. Lane 3: Combined ("With background") stems
    const noisyItems = [];
    let noisyBeacon = null;
    for (let i = 0; i < 8; i++) {
      const x = xOf(i);
      const isEv = i === EVENT_IDX;
      el('circle', {
        cx: x, cy: Y3_ZERO, r: 3.5,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
      }, gNoisy);

      const g = el('g', { opacity: 0 }, gNoisy);
      if (isEv) {
        noisyBeacon = el('circle', {
          cx: x, cy: yResTop, r: 12,
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': 2.5,
          opacity: 0,
        }, g);
        el('line', {
          x1: x - 8, y1: Y3_ZERO, x2: x + 8, y2: Y3_ZERO,
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
          'stroke-linecap': 'round',
        }, g);
      }
      const line = el('line', {
        x1: x, y1: Y3_ZERO, x2: x, y2: Y3_ZERO,
        stroke: isEv ? 'var(--sk-accent)' : 'var(--sk-blue-band)',
        'stroke-width': isEv ? 6.5 : 5.5,
        'stroke-linecap': 'round',
      }, g);
      const dot = el('circle', {
        cx: x, cy: Y3_ZERO, r: isEv ? 9 : 7.5,
        fill: isEv ? 'var(--sk-accent)' : 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': isEv ? 3 : 2.5,
      }, g);
      noisyItems.push({ g, line, dot, x });
    }

    // 7. Transient Lane-2 value plates shown one-at-a-time during Step 2 drops (i != 3)
    const bgPlateCfgs = [
      { cx: 324, y: 442, w: 100 }, // i=0: −0.9 (above zero)
      { cx: 400, y: 501, w: 78 },  // i=1:  0.8 (below zero)
      { cx: 488, y: 442, w: 96 },  // i=2: −1.1 (above zero; readout-bg hidden until i=3)
      null,                        // i=3: uses static readout-bg (−0.6)
      { cx: 664, y: 501, w: 78 },  // i=4:  1.0 (below zero)
      { cx: 752, y: 442, w: 100 }, // i=5: −0.8 (above zero)
      { cx: 840, y: 501, w: 78 },  // i=6:  0.9 (below zero)
      { cx: 916, y: 442, w: 96 },  // i=7: −1.0 (above zero; fits inside x=972)
    ];
    const bgPlates = [];
    for (let i = 0; i < 8; i++) {
      const cfg = bgPlateCfgs[i];
      if (!cfg) {
        bgPlates.push(null);
        continue;
      }
      const g = el('g', { opacity: 0 }, gBgVals);
      el('rect', {
        x: cfg.cx - cfg.w / 2, y: cfg.y, width: cfg.w, height: 46, rx: 10,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 2.5,
      }, g);
      const txt = el('text', {
        x: cfg.cx, y: cfg.y + 37,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': 43,
        'font-weight': 650,
        fill: 'var(--sk-navy)',
      }, g);
      txt.textContent = fmtVal(BG[i], true);
      bgPlates.push(g);
    }

    // Dirty-checking cache to keep per-frame DOM writes well below budget
    const wm = new WeakMap();
    const setAttr = (node, k, v) => {
      if (!node) return;
      let rec = wm.get(node);
      if (!rec) { rec = Object.create(null); wm.set(node, rec); }
      const sv = String(v);
      if (rec[k] !== sv) {
        rec[k] = sv;
        node.setAttribute(k, sv);
      }
    };
    const setText = (node, v) => {
      if (!node) return;
      let rec = wm.get(node);
      if (!rec) { rec = Object.create(null); wm.set(node, rec); }
      const sv = String(v);
      if (rec._t !== sv) {
        rec._t = sv;
        node.textContent = sv;
      }
    };

    const readoutCleanVal = q('readout-clean-val');
    const readoutBgVal = q('readout-bg-val');
    const readoutNoisyVal = q('readout-noisy-val');
    setText(readoutCleanVal, '\u2013');
    setText(readoutBgVal, fmtVal(BG[EVENT_IDX], false));
    setText(readoutNoisyVal, '\u2013');

    this._s = {
      step: 1,
      EVENT_IDX,
      CLEAN,
      BG,
      NOISY,
      SCALE,
      Y1_ZERO,
      Y2_ZERO,
      Y3_ZERO,
      xOf,
      yOf1,
      yOf2,
      yOf3,
      fmtVal,
      setAttr,
      setText,
      fogBack: q('fog-back'),
      fogMid: q('fog-mid'),
      fogFront: q('fog-front'),
      lane2Mist: q('lane2-mist'),
      lane3Mist: q('lane3-mist'),
      eventBeam: q('event-beam'),
      guide4: q('guide-4'),
      lanternFlame: q('lantern-flame'),
      cleanCursor: q('clean-cursor'),
      noisyHead: q('noisy-head'),
      readoutClean: q('readout-clean'),
      readoutCleanVal,
      readoutBg: q('readout-bg'),
      readoutBgVal,
      readoutNoisy: q('readout-noisy'),
      readoutNoisyVal,
      tick4Pill: q('tick-4-pill'),
      alignLines,
      cleanItems,
      cleanBeacon,
      bgItems,
      dropItems,
      gGhost,
      gCancel,
      noisyItems,
      noisyBeacon,
      bgPlates,
    };
  },

  step(n, api) {
    if (!this._s) return;
    const clamped = Math.max(1, Math.min(3, Math.round(n) || 1));
    this._s.step = clamped;
  },

  draw(api, t, dt) {
    const s = this._s;
    if (!s) return;

    const { setAttr, setText, xOf, yOf1, yOf2, yOf3, fmtVal } = s;
    const { EVENT_IDX, CLEAN, BG, NOISY, SCALE, Y1_ZERO, Y2_ZERO, Y3_ZERO } = s;
    const started = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    const u = Math.max(0, t - started);
    const step = s.step;

    const clamp = (x, a, b) => (x < a ? a : (x > b ? b : x));
    const lerp = (a, b, p) => a + (b - a) * p;
    const easeOutCubic = (p) => 1 - Math.pow(1 - p, 3);
    const easeInOutCubic = (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
    const easeOutBack = (p) => {
      const c1 = 1.1;
      const c3 = c1 + 1;
      return 1 + c3 * Math.pow(p - 1, 3) + c1 * Math.pow(p - 1, 2);
    };
    const popScale = (p, amp) => 1 + amp * Math.sin(Math.PI * clamp(p, 0, 1));
    const centerScale = (cx, cy, sc) => (
      sc === 1
        ? ''
        : 'translate(' + cx + ' ' + cy + ') scale(' + sc.toFixed(3) + ') translate(' + (-cx) + ' ' + (-cy) + ')'
    );

    // --- 1. Always-alive ambient motion with independent natural rhythms ---
    const fBackX = Math.sin(t * 0.37) * 28;
    const fBackY = Math.cos(t * 0.57) * 3;
    const fMidX = Math.sin(t * 0.46 + 1.1) * -36;
    const fMidY = Math.sin(t * 0.68) * 4;
    const fFrontX = Math.sin(t * 0.55 + 2.4) * 22;
    const l2MistX = Math.sin(t * 0.41 + 0.5) * 24;
    const l2MistY = Math.cos(t * 0.67) * 2;
    const l3MistX = Math.cos(t * 0.33 + 0.8) * 16;
    const l3MistY = Math.sin(t * 0.53) * 1.5;

    s.fogBack.style.transform = 'translate(' + fBackX.toFixed(1) + 'px, ' + fBackY.toFixed(1) + 'px)';
    s.fogMid.style.transform = 'translate(' + fMidX.toFixed(1) + 'px, ' + fMidY.toFixed(1) + 'px)';
    s.fogFront.style.transform = 'translateX(' + fFrontX.toFixed(1) + 'px)';
    setAttr(s.lane2Mist, 'transform', 'translate(' + l2MistX.toFixed(1) + ' ' + l2MistY.toFixed(1) + ')');
    setAttr(s.lane3Mist, 'transform', 'translate(' + l3MistX.toFixed(1) + ' ' + l3MistY.toFixed(1) + ')');

    let flameFlare = 0;
    let activeAlignIdx = -1;
    let cursorX = xOf(EVENT_IDX);
    let cursorOp = 1;
    let headX = xOf(EVENT_IDX);
    let headOp = 0.25;

    let cleanReadOp = 1;
    let cleanReadTxt = fmtVal(CLEAN[EVENT_IDX], false);
    let cleanReadCol = 'var(--sk-accent)';
    let cleanReadSc = 1;

    let bgReadOp = 0;
    let bgReadSc = 1;

    let noisyReadOp = 0.35;
    let noisyReadTxt = '\u2013';
    let noisyReadCol = 'var(--sk-navy)';
    let noisyReadSc = 1;

    let ghostOp = 0;
    let cancelOp = 0;
    let tick4Width = 3;

    // Gentle beacon ring pulse parameters (offset rhythms)
    const cPulse = 0.5 + 0.5 * Math.sin(t * 2.5);
    const nPulse = 0.5 + 0.5 * Math.sin(t * 2.1 + 1.4);

    if (step === 1) {
      // --- STEP 1: Clean cursor sweeps 1..8 and draws the isolated pulse at sample 4 ---
      const C1 = 7.6;
      const p = u % C1;
      const starts = [0.00, 0.40, 0.80, 1.20, 1.85, 2.25, 2.65, 3.05];
      const ends   = [0.40, 0.80, 1.20, 1.85, 2.25, 2.65, 3.05, 3.45];
      const resetMul = p < 6.75 ? 1 : (1 - easeInOutCubic(clamp((p - 6.75) / 0.60, 0, 1)));

      // Determine clean cursor position
      if (p < 3.45) {
        let curI = 0;
        for (let i = 0; i < 8; i++) {
          if (p >= starts[i]) curI = i;
        }
        if (curI === 0) {
          cursorX = xOf(0);
        } else {
          const moveDur = (ends[curI] - starts[curI]) * 0.35;
          const mp = easeInOutCubic(clamp((p - starts[curI]) / moveDur, 0, 1));
          cursorX = lerp(xOf(curI - 1), xOf(curI), mp);
        }
        activeAlignIdx = curI;
      } else if (p < 4.15) {
        cursorX = lerp(xOf(7), xOf(EVENT_IDX), easeInOutCubic((p - 3.45) / 0.70));
      } else if (p < 6.75) {
        cursorX = xOf(EVENT_IDX);
      } else {
        cursorX = lerp(xOf(EVENT_IDX), xOf(0), easeInOutCubic(clamp((p - 6.75) / 0.80, 0, 1)));
      }

      // Draw clean stems
      for (let i = 0; i < 8; i++) {
        const it = s.cleanItems[i];
        const s0 = starts[i];
        const e0 = ends[i];
        const drawStart = i === 0 ? 0.0 : s0 + (e0 - s0) * 0.34;
        if (p < drawStart) {
          setAttr(it.g, 'opacity', 0);
        } else {
          const gp = clamp((p - drawStart) / (e0 - drawStart), 0, 1);
          const op = clamp(gp * 2.2, 0, 1) * resetMul;
          setAttr(it.g, 'opacity', op.toFixed(2));
          if (i === EVENT_IDX) {
            const hEase = easeOutBack(gp);
            const curY = Y1_ZERO - CLEAN[i] * SCALE * hEase;
            setAttr(it.line, 'y2', curY.toFixed(1));
            setAttr(it.dot, 'cy', curY.toFixed(1));
            setAttr(it.dot, 'r', (9 * (0.65 + 0.35 * easeOutCubic(gp))).toFixed(2));
          } else {
            const r = 7 * easeOutBack(gp);
            setAttr(it.dot, 'r', Math.max(0.5, r).toFixed(2));
          }
        }
      }

      // Event beacon ring & lantern flare on sample 4
      if (p >= 1.42 && p < 6.85) {
        flameFlare = clamp(1 - Math.abs(p - 1.72) / 0.48, 0, 1) * 0.9 + 0.25 * cPulse;
        const bOp = (0.28 + 0.32 * cPulse) * resetMul;
        setAttr(s.cleanBeacon, 'cy', yOf1(CLEAN[EVENT_IDX]).toFixed(1));
        setAttr(s.cleanBeacon, 'r', (11 + 4.5 * cPulse).toFixed(2));
        setAttr(s.cleanBeacon, 'opacity', bOp.toFixed(2));
        tick4Width = p >= 1.42 && p < 2.2 ? 4.2 : 3.2;
      } else {
        setAttr(s.cleanBeacon, 'opacity', 0);
      }

      // Clean readout plate ("–" until sample 4 rises, then "1" in orange)
      if (p < 1.42) {
        cleanReadTxt = '\u2013';
        cleanReadCol = 'var(--sk-navy)';
        cleanReadOp = 1;
      } else if (p < 7.05) {
        cleanReadTxt = fmtVal(CLEAN[EVENT_IDX], false);
        cleanReadCol = 'var(--sk-accent)';
        cleanReadOp = 1;
        cleanReadSc = popScale((p - 1.42) / 0.38, 0.16);
      } else if (p < 7.35) {
        cleanReadTxt = fmtVal(CLEAN[EVENT_IDX], false);
        cleanReadCol = 'var(--sk-accent)';
        cleanReadOp = 1 - (p - 7.05) / 0.30;
      } else {
        cleanReadTxt = '\u2013';
        cleanReadCol = 'var(--sk-navy)';
        cleanReadOp = clamp((p - 7.35) / 0.22, 0, 1);
      }

      // Quiet Lanes 2 & 3 in Step 1
      for (let i = 0; i < 8; i++) {
        setAttr(s.bgItems[i].g, 'opacity', 0);
        setAttr(s.dropItems[i].g, 'opacity', 0);
        setAttr(s.noisyItems[i].g, 'opacity', 0);
        if (s.bgPlates[i]) setAttr(s.bgPlates[i], 'opacity', 0);
      }
      setAttr(s.noisyBeacon, 'opacity', 0);
      headX = xOf(EVENT_IDX);
      headOp = 0.22;
      bgReadOp = 0;
      noisyReadOp = 0.38;
      noisyReadTxt = '\u2013';
      noisyReadCol = 'var(--sk-navy)';
      ghostOp = 0;
      cancelOp = 0;

    } else if (step === 2) {
      // --- STEP 2: Background drops point-by-point & cancels sample 4 (+1.0 − 0.6 = 0.4) ---
      const C2 = 9.2;
      const p = u % C2;
      const starts = [0.06, 0.60, 1.14, 1.68, 2.98, 3.52, 4.06, 4.60];
      const ends   = [0.60, 1.14, 1.68, 2.98, 3.52, 4.06, 4.60, 5.14];
      const resetMul = p < 8.30 ? 1 : (1 - easeInOutCubic(clamp((p - 8.30) / 0.58, 0, 1)));

      // Lane 1 Clean remains solidly visible throughout Step 2
      for (let i = 0; i < 8; i++) {
        const it = s.cleanItems[i];
        setAttr(it.g, 'opacity', 1);
        if (i === EVENT_IDX) {
          setAttr(it.line, 'y2', yOf1(CLEAN[i]).toFixed(1));
          setAttr(it.dot, 'cy', yOf1(CLEAN[i]).toFixed(1));
          setAttr(it.dot, 'r', 9);
        } else {
          setAttr(it.dot, 'r', 7);
        }
      }
      setAttr(s.cleanBeacon, 'cy', yOf1(CLEAN[EVENT_IDX]).toFixed(1));
      setAttr(s.cleanBeacon, 'r', (11 + 4 * cPulse).toFixed(2));
      setAttr(s.cleanBeacon, 'opacity', (0.24 + 0.28 * cPulse).toFixed(2));
      cursorX = xOf(EVENT_IDX);
      cleanReadTxt = fmtVal(CLEAN[EVENT_IDX], false);
      cleanReadCol = 'var(--sk-accent)';
      cleanReadOp = 1;

      // Recorder head glides across Lane 3 following each incoming background drop
      headOp = u < 0.18 ? lerp(0.25, 1, easeOutCubic(u / 0.18)) : 1;
      if (p < 5.14) {
        let curI = 0;
        for (let i = 0; i < 8; i++) {
          if (p >= starts[i]) curI = i;
        }
        if (curI === 0) {
          headX = xOf(0);
        } else {
          const mp = easeInOutCubic(clamp((p - starts[curI]) / 0.20, 0, 1));
          headX = lerp(xOf(curI - 1), xOf(curI), mp);
        }
        if (p >= starts[0]) activeAlignIdx = curI;
      } else if (p < 5.74) {
        headX = lerp(xOf(7), xOf(EVENT_IDX), easeInOutCubic((p - 5.14) / 0.60));
      } else if (p < 8.30) {
        headX = xOf(EVENT_IDX);
      } else {
        headX = lerp(xOf(EVENT_IDX), xOf(0), easeInOutCubic(clamp((p - 8.30) / 0.84, 0, 1)));
      }

      // Dashed orange +1.0 ghost pulse ready inside Lane 3 before impact
      const ghostFade = (u < 0.25 && p < 0.30) ? easeOutCubic(u / 0.25) : 1;
      ghostOp = ghostFade * (p >= 2.52 && p < 8.30 ? 0.58 : 0.72);

      // Process each background sample, its vertical drop, Lane 3 result, and Lane 2 plate
      for (let i = 0; i < 8; i++) {
        const s0 = starts[i];
        const e0 = ends[i];
        const bgIt = s.bgItems[i];
        const dIt = s.dropItems[i];
        const nIt = s.noisyItems[i];
        const plate = s.bgPlates[i];

        if (i !== EVENT_IDX) {
          const tDrawEnd = s0 + 0.16;
          const tDropEnd = s0 + 0.44;
          if (p < s0) {
            setAttr(bgIt.g, 'opacity', 0);
            setAttr(dIt.g, 'opacity', 0);
            setAttr(nIt.g, 'opacity', 0);
            if (plate) setAttr(plate, 'opacity', 0);
          } else {
            // 1. Background stem in Lane 2
            const bgP = clamp((p - s0) / 0.16, 0, 1);
            const bgY = Y2_ZERO - BG[i] * SCALE * easeOutCubic(bgP);
            setAttr(bgIt.g, 'opacity', (clamp(bgP * 3, 0, 1) * resetMul).toFixed(2));
            setAttr(bgIt.line, 'y2', bgY.toFixed(1));
            setAttr(bgIt.dot, 'cy', bgY.toFixed(1));

            // 2. Transient value plate (one at a time, fades smoothly out at end of sample)
            if (plate) {
              let pOp = 0;
              if (p < s0 + 0.08) pOp = (p - s0) / 0.08;
              else if (p < s0 + 0.42) pOp = 1;
              else if (p < e0) pOp = 1 - (p - (s0 + 0.42)) / (e0 - (s0 + 0.42));
              setAttr(plate, 'opacity', clamp(pOp, 0, 1).toFixed(2));
            }

            // 3. Traveling drop vector from Lane 2 zero down to Lane 3 zero
            if (p >= tDrawEnd && p < e0) {
              const dp = clamp((p - tDrawEnd) / (tDropEnd - tDrawEnd), 0, 1);
              const dy = lerp(Y2_ZERO, Y3_ZERO, easeInOutCubic(dp));
              const dOp = p < tDropEnd ? 1 : 1 - (p - tDropEnd) / (e0 - tDropEnd);
              setAttr(dIt.g, 'transform', 'translate(' + dIt.x + ' ' + dy.toFixed(1) + ')');
              setAttr(dIt.g, 'opacity', clamp(dOp, 0, 1).toFixed(2));
            } else {
              setAttr(dIt.g, 'opacity', 0);
            }

            // 4. Combined stem settles in Lane 3
            if (p >= tDropEnd) {
              const np = clamp((p - tDropEnd) / (e0 - tDropEnd), 0, 1);
              const ny = Y3_ZERO - NOISY[i] * SCALE * easeOutBack(np);
              setAttr(nIt.g, 'opacity', (clamp(np * 3, 0, 1) * resetMul).toFixed(2));
              setAttr(nIt.line, 'y2', ny.toFixed(1));
              setAttr(nIt.dot, 'cy', ny.toFixed(1));
            } else {
              setAttr(nIt.g, 'opacity', 0);
            }
          }
        } else {
          // --- HERO SAMPLE 4 (i === 3): −0.6 drops onto +1.0 -> 0.4 ---
          const tDrawEnd = s0 + 0.30;   // 1.98
          const tDropEnd = s0 + 0.84;   // 2.52
          const tCancelEnd = s0 + 1.12; // 2.80
          const yGhost = yOf3(CLEAN[i]); // 640
          const yRes = yOf3(NOISY[i]);   // 662.8

          if (p < s0) {
            setAttr(bgIt.g, 'opacity', 0);
            setAttr(dIt.g, 'opacity', 0);
            setAttr(nIt.g, 'opacity', 0);
            setAttr(s.noisyBeacon, 'opacity', 0);
          } else {
            // 1. Background −0.6 stem in Lane 2
            const bgP = clamp((p - s0) / 0.30, 0, 1);
            const bgY = Y2_ZERO - BG[i] * SCALE * easeOutCubic(bgP);
            setAttr(bgIt.g, 'opacity', (clamp(bgP * 3, 0, 1) * resetMul).toFixed(2));
            setAttr(bgIt.line, 'y2', bgY.toFixed(1));
            setAttr(bgIt.dot, 'cy', bgY.toFixed(1));

            // 2. Drop travels down to the TOP of the +1.0 orange pulse (y = 640)
            if (p >= tDrawEnd && p < e0) {
              const dp = clamp((p - tDrawEnd) / (tDropEnd - tDrawEnd), 0, 1);
              const dy = lerp(Y2_ZERO, yGhost, easeInOutCubic(dp));
              const dOp = p < tCancelEnd ? 1 : 1 - (p - tCancelEnd) / (e0 - tCancelEnd);
              setAttr(dIt.g, 'transform', 'translate(' + dIt.x + ' ' + dy.toFixed(1) + ')');
              setAttr(dIt.g, 'opacity', clamp(dOp, 0, 1).toFixed(2));
            } else {
              setAttr(dIt.g, 'opacity', 0);
            }

            // 3. Orange pulse squashes smoothly from +1.0 (640) down to +0.4 (662.8)
            if (p >= tDropEnd - 0.04) {
              const fadeIn = clamp((p - (tDropEnd - 0.04)) / 0.08, 0, 1);
              const cp = easeOutCubic(clamp((p - tDropEnd) / (tCancelEnd - tDropEnd), 0, 1));
              const curY = lerp(yGhost, yRes, cp);
              setAttr(nIt.g, 'opacity', (fadeIn * resetMul).toFixed(2));
              setAttr(nIt.line, 'y2', curY.toFixed(1));
              setAttr(nIt.dot, 'cy', curY.toFixed(1));
              setAttr(nIt.dot, 'r', 9);
              setAttr(s.noisyBeacon, 'cy', curY.toFixed(1));
              setAttr(s.noisyBeacon, 'r', (11 + 4.2 * nPulse).toFixed(2));
              setAttr(s.noisyBeacon, 'opacity', ((0.28 + 0.30 * nPulse) * cp * resetMul).toFixed(2));
            } else {
              setAttr(nIt.g, 'opacity', 0);
              setAttr(s.noisyBeacon, 'opacity', 0);
            }

            // 4. Offset blue cancellation arrow (640 -> 662.8)
            if (p >= tDropEnd) {
              cancelOp = 0.90 * easeOutCubic(clamp((p - tDropEnd) / 0.28, 0, 1)) * resetMul;
            }
            if (p >= s0 && p < e0 + 0.35) {
              flameFlare = Math.sin(Math.PI * clamp((p - s0) / (e0 + 0.35 - s0), 0, 1)) * 0.85;
              tick4Width = 4.2;
            }
          }
        }
      }

      // Readout plates in Step 2 (readout-bg stays hidden until i=3 so i=2's "−1.1" has clean room)
      if (p >= starts[EVENT_IDX] && p < 8.30) {
        bgReadOp = clamp((p - starts[EVENT_IDX]) / 0.18, 0, 1);
        bgReadSc = popScale((p - starts[EVENT_IDX]) / 0.34, 0.14);
      } else if (p >= 8.30) {
        bgReadOp = 1 - clamp((p - 8.30) / 0.45, 0, 1);
      } else {
        bgReadOp = 0;
      }

      if (p < 2.65) {
        noisyReadTxt = '\u2013';
        noisyReadCol = 'var(--sk-navy)';
        noisyReadOp = 1;
      } else if (p < 8.30) {
        noisyReadTxt = fmtVal(NOISY[EVENT_IDX], false);
        noisyReadCol = 'var(--sk-accent)';
        noisyReadOp = 1;
        noisyReadSc = popScale((p - 2.65) / 0.36, 0.18);
      } else if (p < 8.58) {
        noisyReadTxt = fmtVal(NOISY[EVENT_IDX], false);
        noisyReadCol = 'var(--sk-accent)';
        noisyReadOp = 1 - (p - 8.30) / 0.28;
      } else {
        noisyReadTxt = '\u2013';
        noisyReadCol = 'var(--sk-navy)';
        noisyReadOp = clamp((p - 8.62) / 0.32, 0, 1);
      }

    } else {
      // --- STEP 3: Both traces replay in sync for side-by-side comparison ---
      const C3 = 8.4;
      const p = u % C3;
      const firstPass = u < C3;
      const starts = [0.06, 0.52, 0.98, 1.44, 2.44, 2.90, 3.36, 3.82];
      const ends   = [0.52, 0.98, 1.44, 2.44, 2.90, 3.36, 3.82, 4.28];

      // Smooth fade from Step 2 hold down to etched base (0.24) on very first beat
      let baseDim = 0.24;
      let readDim = 0.55;
      let cancelDim = 0.25;
      if (firstPass && u < 0.28) {
        const dp = easeOutCubic(u / 0.28);
        baseDim = lerp(1.0, 0.24, dp);
        readDim = lerp(1.0, 0.55, dp);
        cancelDim = lerp(0.90, 0.25, dp);
      } else if (p >= 7.40) {
        const dp = easeInOutCubic(clamp((p - 7.40) / 0.88, 0, 1));
        baseDim = lerp(1.0, 0.24, dp);
        readDim = lerp(1.0, 0.55, dp);
        cancelDim = lerp(0.90, 0.25, dp);
      }

      // Synchronized cursor & recorder head movement
      let syncX = xOf(0);
      if (p < 4.28) {
        let curI = 0;
        for (let i = 0; i < 8; i++) {
          if (p >= starts[i]) curI = i;
        }
        if (curI === 0) {
          syncX = xOf(0);
        } else {
          const mp = easeInOutCubic(clamp((p - starts[curI]) / 0.16, 0, 1));
          syncX = lerp(xOf(curI - 1), xOf(curI), mp);
        }
        if (p >= starts[0]) activeAlignIdx = curI;
      } else if (p < 4.92) {
        syncX = lerp(xOf(7), xOf(EVENT_IDX), easeInOutCubic((p - 4.28) / 0.64));
      } else if (p < 7.40) {
        syncX = xOf(EVENT_IDX);
      } else {
        syncX = lerp(xOf(EVENT_IDX), xOf(0), easeInOutCubic(clamp((p - 7.40) / 0.94, 0, 1)));
      }
      cursorX = syncX;
      headX = syncX;
      cursorOp = 1;
      headOp = 1;

      // Keep Step 3 clean of transient bg plates so permanent sample-4 readouts stay crisp
      for (let i = 0; i < 8; i++) {
        if (s.bgPlates[i]) setAttr(s.bgPlates[i], 'opacity', 0);
      }

      ghostOp = 0.56;
      cancelOp = cancelDim;

      for (let i = 0; i < 8; i++) {
        const s0 = starts[i];
        const e0 = ends[i];
        const cIt = s.cleanItems[i];
        const bIt = s.bgItems[i];
        const dIt = s.dropItems[i];
        const nIt = s.noisyItems[i];

        // Etched stems remain aligned at exact final heights across replays
        if (i === EVENT_IDX) {
          setAttr(cIt.line, 'y2', yOf1(CLEAN[i]).toFixed(1));
          setAttr(cIt.dot, 'cy', yOf1(CLEAN[i]).toFixed(1));
          setAttr(bIt.line, 'y2', yOf2(BG[i]).toFixed(1));
          setAttr(bIt.dot, 'cy', yOf2(BG[i]).toFixed(1));
          setAttr(nIt.line, 'y2', yOf3(NOISY[i]).toFixed(1));
          setAttr(nIt.dot, 'cy', yOf3(NOISY[i]).toFixed(1));
        } else {
          setAttr(bIt.line, 'y2', yOf2(BG[i]).toFixed(1));
          setAttr(bIt.dot, 'cy', yOf2(BG[i]).toFixed(1));
          setAttr(nIt.line, 'y2', yOf3(NOISY[i]).toFixed(1));
          setAttr(nIt.dot, 'cy', yOf3(NOISY[i]).toFixed(1));
        }

        const isLit = p >= s0 && p < 7.40;
        if (!isLit) {
          setAttr(cIt.g, 'opacity', baseDim.toFixed(2));
          setAttr(bIt.g, 'opacity', baseDim.toFixed(2));
          setAttr(nIt.g, 'opacity', baseDim.toFixed(2));
          setAttr(dIt.g, 'opacity', 0);
          setAttr(cIt.dot, 'r', i === EVENT_IDX ? 9 : 7);
          setAttr(nIt.dot, 'r', i === EVENT_IDX ? 9 : 7.5);
          if (i === EVENT_IDX) {
            setAttr(s.cleanBeacon, 'opacity', (baseDim * 0.25).toFixed(2));
            setAttr(s.noisyBeacon, 'opacity', (baseDim * 0.25).toFixed(2));
          }
        } else if (i !== EVENT_IDX) {
          const hitP = clamp((p - s0) / 0.14, 0, 1);
          const litOp = lerp(baseDim, 1, hitP);
          setAttr(cIt.g, 'opacity', litOp.toFixed(2));
          setAttr(cIt.dot, 'r', (7 * popScale((p - s0) / 0.24, 0.24)).toFixed(2));
          setAttr(bIt.g, 'opacity', litOp.toFixed(2));

          // Synchronized drop from Lane 2 to Lane 3
          const dropS = s0 + 0.08;
          const dropE = s0 + 0.36;
          if (p >= dropS && p < e0) {
            const dp = clamp((p - dropS) / (dropE - dropS), 0, 1);
            const dy = lerp(Y2_ZERO, Y3_ZERO, easeInOutCubic(dp));
            const dOp = p < dropE ? 1 : 1 - (p - dropE) / (e0 - dropE);
            setAttr(dIt.g, 'transform', 'translate(' + dIt.x + ' ' + dy.toFixed(1) + ')');
            setAttr(dIt.g, 'opacity', clamp(dOp, 0, 1).toFixed(2));
          } else {
            setAttr(dIt.g, 'opacity', 0);
          }

          if (p >= dropE) {
            const np = clamp((p - dropE) / 0.10, 0, 1);
            setAttr(nIt.g, 'opacity', lerp(baseDim, 1, np).toFixed(2));
            setAttr(nIt.dot, 'r', (7.5 * popScale((p - dropE) / 0.22, 0.25)).toFixed(2));
          } else {
            setAttr(nIt.g, 'opacity', baseDim.toFixed(2));
            setAttr(nIt.dot, 'r', 7.5);
          }
        } else {
          // Sample 4 synced highlight & cancellation replay (1.44..2.44)
          const hitP = clamp((p - s0) / 0.22, 0, 1);
          const litOp = lerp(baseDim, 1, hitP);
          setAttr(cIt.g, 'opacity', litOp.toFixed(2));
          setAttr(bIt.g, 'opacity', litOp.toFixed(2));
          setAttr(cIt.dot, 'r', (9 * popScale((p - s0) / 0.32, 0.20)).toFixed(2));
          setAttr(s.cleanBeacon, 'cy', yOf1(CLEAN[i]).toFixed(1));
          setAttr(s.cleanBeacon, 'r', (11 + 4 * cPulse).toFixed(2));
          setAttr(s.cleanBeacon, 'opacity', ((0.26 + 0.30 * cPulse) * litOp).toFixed(2));

          const dropS = s0 + 0.26; // 1.70
          const dropE = s0 + 0.70; // 2.14
          const endFade = s0 + 0.90; // 2.34
          if (p >= dropS && p < e0) {
            const dp = clamp((p - dropS) / (dropE - dropS), 0, 1);
            const dy = lerp(Y2_ZERO, yOf3(CLEAN[i]), easeInOutCubic(dp));
            const dOp = p < endFade ? 1 : 1 - (p - endFade) / (e0 - endFade);
            setAttr(dIt.g, 'transform', 'translate(' + dIt.x + ' ' + dy.toFixed(1) + ')');
            setAttr(dIt.g, 'opacity', clamp(dOp, 0, 1).toFixed(2));
          } else {
            setAttr(dIt.g, 'opacity', 0);
          }

          if (p >= dropE) {
            const np = clamp((p - dropE) / 0.20, 0, 1);
            const nOp = lerp(baseDim, 1, np);
            setAttr(nIt.g, 'opacity', nOp.toFixed(2));
            setAttr(nIt.dot, 'r', (9 * popScale((p - dropE) / 0.30, 0.20)).toFixed(2));
            cancelOp = lerp(cancelDim, 0.90, np);
            setAttr(s.noisyBeacon, 'cy', yOf3(NOISY[i]).toFixed(1));
            setAttr(s.noisyBeacon, 'r', (11 + 4.2 * nPulse).toFixed(2));
            setAttr(s.noisyBeacon, 'opacity', ((0.26 + 0.30 * nPulse) * nOp).toFixed(2));
          } else {
            setAttr(nIt.g, 'opacity', baseDim.toFixed(2));
            setAttr(nIt.dot, 'r', 9);
            setAttr(s.noisyBeacon, 'opacity', (baseDim * 0.25).toFixed(2));
          }

          if (p >= s0 && p < e0 + 0.25) {
            flameFlare = Math.sin(Math.PI * clamp((p - s0) / (e0 + 0.25 - s0), 0, 1)) * 0.75;
            tick4Width = 4.2;
          }
        }
      }

      // Permanent readouts stay readable during synchronized replay & pop at sample 4
      cleanReadTxt = fmtVal(CLEAN[EVENT_IDX], false);
      cleanReadCol = 'var(--sk-accent)';
      noisyReadTxt = fmtVal(NOISY[EVENT_IDX], false);
      noisyReadCol = 'var(--sk-accent)';

      if (p < starts[EVENT_IDX]) {
        cleanReadOp = readDim;
        bgReadOp = readDim;
        noisyReadOp = readDim;
      } else if (p < 7.40) {
        const cbP = clamp((p - starts[EVENT_IDX]) / 0.20, 0, 1);
        cleanReadOp = lerp(readDim, 1, cbP);
        bgReadOp = lerp(readDim, 1, cbP);
        cleanReadSc = popScale((p - starts[EVENT_IDX]) / 0.32, 0.12);
        bgReadSc = popScale((p - starts[EVENT_IDX]) / 0.32, 0.10);
        if (p < 2.14) {
          noisyReadOp = readDim;
        } else {
          const nP = clamp((p - 2.14) / 0.18, 0, 1);
          noisyReadOp = lerp(readDim, 1, nP);
          noisyReadSc = popScale((p - 2.14) / 0.32, 0.14);
        }
      } else {
        cleanReadOp = readDim;
        bgReadOp = readDim;
        noisyReadOp = readDim;
      }
    }

    if ((step === 2 && u >= 2.65) || step === 3) {
      noisyReadTxt = fmtVal(NOISY[EVENT_IDX], false);
      noisyReadCol = 'var(--sk-accent)';
      noisyReadOp = 1;
    }

    // --- Apply shared elements ---
    // Lantern flame flicker & warm beam breathing
    const deg = Math.sin(t * 4.1) * 2.6 + Math.sin(t * 7.3) * 1.3;
    const sx = 1 + Math.sin(t * 5.7) * 0.045 + flameFlare * 0.07;
    const sy = 1 + Math.cos(t * 6.3) * 0.065 + flameFlare * 0.16;
    setAttr(
      s.lanternFlame,
      'transform',
      'translate(576 278) rotate(' + deg.toFixed(1) + ') scale(' + sx.toFixed(3) + ' ' + sy.toFixed(3) + ') translate(-576 -278)'
    );
    const beamOp = 0.44 + 0.10 * Math.sin(t * 2.3) + flameFlare * 0.16;
    setAttr(s.eventBeam, 'opacity', clamp(beamOp, 0.38, 0.72).toFixed(2));
    setAttr(s.guide4, 'opacity', clamp(0.75 + 0.25 * flameFlare + (activeAlignIdx === EVENT_IDX ? 0.20 : 0), 0.70, 1).toFixed(2));
    setAttr(s.tick4Pill, 'stroke-width', tick4Width.toFixed(1));

    // Inter-lane alignment guide highlight on the currently active non-event index
    for (let i = 0; i < 8; i++) {
      const line = s.alignLines[i];
      if (!line) continue;
      if (i === activeAlignIdx) {
        setAttr(line, 'stroke', 'var(--sk-blue-line)');
        setAttr(line, 'stroke-width', 3);
        setAttr(line, 'opacity', 0.90);
      } else {
        setAttr(line, 'stroke', 'var(--sk-pale-border)');
        setAttr(line, 'stroke-width', 2);
        setAttr(line, 'opacity', 0.45);
      }
    }

    // Cursors
    setAttr(s.cleanCursor, 'transform', 'translate(' + cursorX.toFixed(1) + ' 0)');
    setAttr(s.cleanCursor, 'opacity', cursorOp.toFixed(2));
    setAttr(s.noisyHead, 'transform', 'translate(' + headX.toFixed(1) + ' 0)');
    setAttr(s.noisyHead, 'opacity', headOp.toFixed(2));

    // Sample-4 overlay (ghost + cancellation arrow)
    setAttr(s.gGhost, 'opacity', clamp(ghostOp, 0, 1).toFixed(2));
    setAttr(s.gCancel, 'opacity', clamp(cancelOp, 0, 1).toFixed(2));

    // Permanent sample-4 readout plates
    setAttr(s.readoutClean, 'opacity', clamp(cleanReadOp, 0, 1).toFixed(2));
    setAttr(s.readoutClean, 'transform', 'translate(480 -30) ' + centerScale(576, 381, cleanReadSc));
    setText(s.readoutCleanVal, cleanReadTxt);
    setAttr(s.readoutCleanVal, 'fill', cleanReadCol);

    setAttr(s.readoutBg, 'opacity', clamp(bgReadOp, 0, 1).toFixed(2));
    setAttr(s.readoutBg, 'transform', 'translate(490 30) ' + centerScale(576, 465, bgReadSc));

    setAttr(s.readoutNoisy, 'opacity', clamp(noisyReadOp, 0, 1).toFixed(2));
    setAttr(s.readoutNoisy, 'transform', 'translate(490 -31) ' + centerScale(576, 708, noisyReadSc));
    setText(s.readoutNoisyVal, noisyReadTxt);
    setAttr(s.readoutNoisyVal, 'fill', noisyReadCol);
  },

  dispose() {
    this._s = null;
  },
});
