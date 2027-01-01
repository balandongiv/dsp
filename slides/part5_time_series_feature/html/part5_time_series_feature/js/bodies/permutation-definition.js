(function () {
  'use strict';

  const SLIDE_ID = 'permutation-definition';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Exact sequence from sentence p2: 1, 2, 3, 4, 5, 6
  const DATA = [1, 2, 3, 4, 5, 6];
  const ORDER = 3;
  const NUM_TRIPLES = DATA.length - ORDER + 1;

  // Six order-3 rank permutations matching sorting tray slots 0..5 left-to-right
  const SLOT_PERMS = [
    [1, 2, 3], // Slot 0: Rank 1 < 2 < 3
    [1, 3, 2], // Slot 1
    [2, 1, 3], // Slot 2
    [2, 3, 1], // Slot 3
    [3, 1, 2], // Slot 4
    [3, 2, 1], // Slot 5
  ];

  // Single coordinate mapping functions aligned with scene.svg.js
  const X_FIRST = 246;
  const X_STEP = 114;
  const Y_ZERO = 630;
  const Y_STEP = 46;
  const PIN_LOCAL_X = [246, 360, 474];
  const DOT_R_IDLE = 9.5;
  const DOT_R_ACTIVE = 10.5;
  const FOOT_OFFSET = 12; // pin foot bottom rests 12 px above dot center
  const LIFT_FOOT_Y = 334; // clearance above value-6 dot (354 - 12 = 342)
  const NOZZLE_LOCAL_X = 304;
  const NOZZLE_Y = 334;
  const SLOT0_X = 157;
  const SLOT0_MOUTH_Y = 690;
  const STACK_CY = [772, 763, 754, 745]; // bottom-up inside Slot 0 (y = 740..780)
  const PIPE_LINK_X = 807;
  const PIPE_LINK_Y0 = 764;
  const PIPE_LINK_Y1 = 777;

  // Pulley / roller / belt geometry for exact rolling kinematics
  const PULLEY_LEFT_X = 20;
  const PULLEY_LEFT_Y = 295;
  const PULLEY_LEFT_R = 8;
  const PULLEY_RIGHT_X = 902;
  const PULLEY_RIGHT_Y = 295;
  const PULLEY_RIGHT_R = 6.5;
  const ROLLER_POS = [
    { x: 232, y: 295, r: 7.5 },
    { x: 360, y: 295, r: 7.5 },
    { x: 488, y: 295, r: 7.5 },
  ];

  // Timing constants (cycles 7.6-9.0 s, holds >= 2.75 s)
  const BEAT_DUR = 1.35;
  const STEP1_CYCLE = 9.0; // 4 * 1.35 = 5.40, hold 5.40..8.15 (2.75 s), reset 8.15..9.00
  const STEP1_HOLD_END = 8.15;
  const STEP2_CYCLE = 7.6; // flow 0.35..2.85, p=4/4..1 at 3.35, H=0 bit at 3.85..7.60 (3.75 s)
  const STEP3_CYCLE = 9.0; // 4 * 1.35 = 5.40, hold+flow 5.40..8.15 (2.75 s), reset 8.15..9.00
  const STEP3_HOLD_END = 8.15;
  const GLIDE_DUR = 0.55;

  function xOf(idx) {
    return X_FIRST + idx * X_STEP;
  }

  function yOf(val) {
    return Y_ZERO - val * Y_STEP;
  }

  function dxForTriple(g) {
    return g * X_STEP;
  }

  function ranksOfTriple(triple) {
    const order = [0, 1, 2].sort(function (a, b) {
      return triple[a] - triple[b] || a - b;
    });
    const ranks = [0, 0, 0];
    for (let r = 0; r < order.length; r++) {
      ranks[order[r]] = r + 1;
    }
    return ranks;
  }

  function slotIndexForRanks(ranks) {
    for (let s = 0; s < SLOT_PERMS.length; s++) {
      const p = SLOT_PERMS[s];
      if (p[0] === ranks[0] && p[1] === ranks[1] && p[2] === ranks[2]) {
        return s;
      }
    }
    return 0;
  }

  function computeEntropy(counts) {
    let total = 0;
    for (let i = 0; i < counts.length; i++) total += counts[i];
    const probs = [];
    let H = 0;
    for (let i = 0; i < counts.length; i++) {
      const p = total > 0 ? counts[i] / total : 0;
      probs.push(p);
      if (p > 0) H -= p * (Math.log(p) / Math.LN2);
    }
    if (Math.abs(H) < 1e-12) H = 0;
    return { probs: probs, H: H, total: total };
  }

  // Derive all triples, slot counts, fraction, and entropy directly from DATA
  const TRIPLES = [];
  const FULL_COUNTS = [0, 0, 0, 0, 0, 0];
  for (let g = 0; g < NUM_TRIPLES; g++) {
    const vals = [DATA[g], DATA[g + 1], DATA[g + 2]];
    const ranks = ranksOfTriple(vals);
    const slot = slotIndexForRanks(ranks);
    FULL_COUNTS[slot] += 1;
    TRIPLES.push({
      g: g,
      values: vals,
      ranks: ranks,
      slot: slot,
      contactY: [
        yOf(vals[0]) - FOOT_OFFSET,
        yOf(vals[1]) - FOOT_OFFSET,
        yOf(vals[2]) - FOOT_OFFSET,
      ],
      tipY: [yOf(vals[0]), yOf(vals[1]), yOf(vals[2])],
    });
  }
  const FULL_STATS = computeEntropy(FULL_COUNTS);
  const TARGET_SLOT = TRIPLES[0].slot; // 0 for strictly increasing sequence
  const TARGET_PROB = FULL_STATS.probs[TARGET_SLOT];
  const FINAL_P_TEXT =
    'p = ' + (Math.abs(TARGET_PROB - Math.round(TARGET_PROB)) < 1e-9 ? String(Math.round(TARGET_PROB)) : TARGET_PROB.toFixed(2));
  const FINAL_H_TEXT =
    'H = ' + (Math.abs(FULL_STATS.H) < 1e-9 ? '0' : FULL_STATS.H.toFixed(2)) + ' bit';

  // Exact analytical sampler for #permutation-definition-conduit:
  // M 157 786 L 157 790 Q 157 796 163 796 L 642 796 Q 648 796 648 790 L 648 739 Q 648 733 654 733 L 664 733
  const CONDUIT_PTS = (function () {
    const pts = [];
    function pushPt(x, y) {
      if (pts.length === 0) {
        pts.push({ x: x, y: y, s: 0 });
      } else {
        const prev = pts[pts.length - 1];
        const dist = Math.hypot(x - prev.x, y - prev.y);
        if (dist > 1e-6) pts.push({ x: x, y: y, s: prev.s + dist });
      }
    }
    function pushQuad(x0, y0, cx, cy, x1, y1, steps) {
      for (let i = 1; i <= steps; i++) {
        const u = i / steps;
        const m = 1 - u;
        pushPt(
          m * m * x0 + 2 * m * u * cx + u * u * x1,
          m * m * y0 + 2 * m * u * cy + u * u * y1
        );
      }
    }
    pushPt(157, 786);
    pushPt(157, 790);
    pushQuad(157, 790, 157, 796, 163, 796, 8);
    pushPt(642, 796);
    pushQuad(642, 796, 648, 796, 648, 790, 8);
    pushPt(648, 739);
    pushQuad(648, 739, 648, 733, 654, 733, 8);
    pushPt(664, 733);
    return pts;
  })();
  const CONDUIT_LEN = CONDUIT_PTS[CONDUIT_PTS.length - 1].s;

  function sampleConduit(u) {
    const s = Math.max(0, Math.min(1, u)) * CONDUIT_LEN;
    for (let i = 1; i < CONDUIT_PTS.length; i++) {
      const a = CONDUIT_PTS[i - 1];
      const b = CONDUIT_PTS[i];
      if (s <= b.s) {
        const f = b.s > a.s ? (s - a.s) / (b.s - a.s) : 0;
        return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f };
      }
    }
    const last = CONDUIT_PTS[CONDUIT_PTS.length - 1];
    return { x: last.x, y: last.y };
  }

  function clamp01(x) {
    return x < 0 ? 0 : x > 1 ? 1 : x;
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function easeInOutCubic(u) {
    const x = clamp01(u);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  }

  function dropProgress(u) {
    const x = clamp01(u);
    if (x < 0.72) {
      const k = x / 0.72;
      return k * k;
    }
    const v = (x - 0.72) / 0.28;
    return 1 - 0.05 * Math.sin(v * Math.PI) * (1 - v);
  }

  function cubicPt(p0, p1, p2, p3, u) {
    const m = 1 - u;
    return (
      m * m * m * p0 +
      3 * m * m * u * p1 +
      3 * m * u * u * p2 +
      u * u * u * p3
    );
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return node;
  }

  function clearGroup(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function q(slide, suffix) {
    return slide.querySelector('#' + SLIDE_ID + '-' + suffix);
  }

  // Runtime state scoped cleanly inside the closure
  let refs = null;
  let attrCache = new WeakMap();
  let currentStep = 1;
  let prevStep = 0;
  let lastDx = 0;
  let lastPinY = [LIFT_FOOT_Y, LIFT_FOOT_Y, LIFT_FOOT_Y];
  let lastStackAlpha = [0, 0, 0, 0];
  let transFromDx = 0;
  let transFromPinY = [LIFT_FOOT_Y, LIFT_FOOT_Y, LIFT_FOOT_Y];
  let transFromStack = [0, 0, 0, 0];
  let transActive = false;

  function setAttr(el, name, val) {
    if (!el) return;
    let map = attrCache.get(el);
    if (!map) {
      map = Object.create(null);
      attrCache.set(el, map);
    }
    const str = String(val);
    if (map[name] !== str) {
      map[name] = str;
      el.setAttribute(name, str);
    }
  }

  function setText(el, val) {
    if (!el) return;
    const str = String(val);
    if (el.textContent !== str) {
      el.textContent = str;
    }
  }

  function buildStaticDataParts() {
    clearGroup(refs.grid);
    clearGroup(refs.yticks);
    clearGroup(refs.xticks);
    clearGroup(refs.stems);
    clearGroup(refs.flow);
    clearGroup(refs.tokens);

    // Subtle integer guides across the plot area
    const maxVal = Math.max.apply(null, DATA);
    for (let v = 1; v <= maxVal; v++) {
      const y = yOf(v);
      const isMajor = v % 2 === 0;
      refs.grid.appendChild(
        svgEl('line', {
          x1: 176,
          y1: y,
          x2: 874,
          y2: y,
          stroke: isMajor ? 'var(--sk-pale-border)' : 'var(--sk-pale-strong)',
          'stroke-width': isMajor ? '2' : '1.5',
          'stroke-dasharray': isMajor ? '6 8' : 'none',
        })
      );
    }

    // Y-axis ticks (4 numbered ticks: 0, 2, 4, 6; minor tick marks at 1, 3, 5)
    for (let v = 0; v <= maxVal; v++) {
      const y = yOf(v);
      if (v % 2 === 0) {
        refs.yticks.appendChild(
          svgEl('line', {
            x1: 166,
            y1: y,
            x2: 176,
            y2: y,
            stroke: 'var(--sk-navy)',
            'stroke-width': '3.5',
            'stroke-linecap': 'round',
          })
        );
        const label = svgEl('text', {
          x: 145,
          y: y + 14,
          'text-anchor': 'end',
          'font-family': 'inherit',
          'font-size': '43',
          'font-weight': '650',
          fill: 'var(--sk-navy)',
        });
        label.textContent = String(v);
        refs.yticks.appendChild(label);
      } else {
        refs.yticks.appendChild(
          svgEl('line', {
            x1: 170,
            y1: y,
            x2: 176,
            y2: y,
            stroke: 'var(--sk-blue-line)',
            'stroke-width': '2.5',
            'stroke-linecap': 'round',
          })
        );
      }
    }

    // X-axis sample indices (shown 1..6) and data stems/dots
    refs.stemsArr = [];
    refs.dotsArr = [];
    refs.dotCoresArr = [];
    for (let i = 0; i < DATA.length; i++) {
      const x = xOf(i);
      const y = yOf(DATA[i]);

      const xLbl = svgEl('text', {
        x: x,
        y: 676,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': '43',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      });
      xLbl.textContent = String(i + 1);
      refs.xticks.appendChild(xLbl);

      const stem = svgEl('line', {
        x1: x,
        y1: Y_ZERO,
        x2: x,
        y2: y + 9.5,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '6',
        'stroke-linecap': 'round',
      });
      refs.stems.appendChild(stem);

      refs.stems.appendChild(
        svgEl('rect', {
          x: x - 8,
          y: Y_ZERO - 4,
          width: 16,
          height: 8,
          rx: 3,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.2',
        })
      );

      const dot = svgEl('circle', {
        cx: x,
        cy: y,
        r: DOT_R_IDLE,
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3',
      });
      refs.stems.appendChild(dot);

      const core = svgEl('circle', {
        cx: x,
        cy: y,
        r: 3.4,
        fill: 'var(--sk-blue-mid)',
      });
      refs.stems.appendChild(core);

      refs.stemsArr.push(stem);
      refs.dotsArr.push(dot);
      refs.dotCoresArr.push(core);
    }

    // Fraction flow beads along conduit + one pulse bead for p -> H link
    refs.flowBeads = [];
    for (let i = 0; i < NUM_TRIPLES; i++) {
      const bead = svgEl('circle', {
        cx: 157,
        cy: 786,
        r: 4.2,
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '1.6',
        opacity: '0',
      });
      refs.flow.appendChild(bead);
      refs.flowBeads.push(bead);
    }
    refs.linkBead = svgEl('circle', {
      cx: PIPE_LINK_X,
      cy: PIPE_LINK_Y0,
      r: 4.2,
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': '1.6',
      opacity: '0',
    });
    refs.flow.appendChild(refs.linkBead);

    // Stacked tokens inside Slot 0 (with three tiny stamped pin marks)
    refs.stackTokens = [];
    for (let k = 0; k < NUM_TRIPLES; k++) {
      const g = svgEl('g', {
        transform: 'translate(' + SLOT0_X + ' ' + STACK_CY[k] + ')',
        opacity: '0',
      });
      g.appendChild(
        svgEl('rect', {
          x: -27,
          y: -3.75,
          width: 54,
          height: 7.5,
          rx: 3.75,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2',
        })
      );
      g.appendChild(svgEl('circle', { cx: -12, cy: 0, r: 1.3, fill: 'var(--sk-card)' }));
      g.appendChild(svgEl('circle', { cx: 0, cy: 0, r: 1.3, fill: 'var(--sk-card)' }));
      g.appendChild(svgEl('circle', { cx: 12, cy: 0, r: 1.3, fill: 'var(--sk-card)' }));
      refs.tokens.appendChild(g);
      refs.stackTokens.push(g);
    }

    // In-flight stamped rank chips matching the ascending 3-bar pattern of Slot 0
    refs.flyTokens = [];
    for (let k = 0; k < NUM_TRIPLES; k++) {
      const g = svgEl('g', {
        transform: 'translate(0 0) scale(1 1)',
        opacity: '0',
      });
      g.appendChild(
        svgEl('rect', {
          x: -18,
          y: -12,
          width: 36,
          height: 24,
          rx: 5,
          fill: 'var(--sk-accent-soft)',
          stroke: 'var(--sk-accent)',
          'stroke-width': '2.5',
        })
      );
      // Ascending mini-bars for rank (1, 2, 3)
      g.appendChild(svgEl('rect', { x: -12, y: 2, width: 6, height: 6, rx: 1.2, fill: 'var(--sk-accent)' }));
      g.appendChild(svgEl('rect', { x: -3, y: -3, width: 6, height: 11, rx: 1.2, fill: 'var(--sk-accent)' }));
      g.appendChild(svgEl('rect', { x: 6, y: -8, width: 6, height: 16, rx: 1.2, fill: 'var(--sk-accent)' }));
      refs.tokens.appendChild(g);
      refs.flyTokens.push(g);
    }
  }

  function applyCarriageKinematics(dx) {
    const radToDeg = 180 / Math.PI;
    setAttr(refs.stamp, 'transform', 'translate(' + dx.toFixed(2) + ' 0)');
    setAttr(refs.belt, 'stroke-dashoffset', (-dx).toFixed(1));
    setAttr(
      refs.pulleyLeft,
      'transform',
      'translate(' + PULLEY_LEFT_X + ' ' + PULLEY_LEFT_Y + ') rotate(' + ((dx / PULLEY_LEFT_R) * radToDeg).toFixed(1) + ')'
    );
    setAttr(
      refs.pulleyRight,
      'transform',
      'translate(' + PULLEY_RIGHT_X + ' ' + PULLEY_RIGHT_Y + ') rotate(' + ((dx / PULLEY_RIGHT_R) * radToDeg).toFixed(1) + ')'
    );
    for (let i = 0; i < ROLLER_POS.length; i++) {
      const rp = ROLLER_POS[i];
      setAttr(
        refs.rollers[i],
        'transform',
        'translate(' + rp.x + ' ' + rp.y + ') rotate(' + ((dx / rp.r) * radToDeg).toFixed(1) + ')'
      );
    }
  }

  function applyPinsAndRankLine(pinFootY, pinTipStroke, rankVisCount, rankBlend, rankStroke, rankDashOffset, rankOpacity) {
    for (let k = 0; k < 3; k++) {
      setAttr(refs.pins[k], 'transform', 'translate(' + PIN_LOCAL_X[k] + ' ' + pinFootY[k].toFixed(2) + ')');
      setAttr(refs.pinTips[k], 'stroke', pinTipStroke[k]);
    }
    if (rankOpacity <= 0.01 || rankVisCount < 2) {
      setAttr(refs.rankLine, 'opacity', '0');
    } else {
      const p0x = PIN_LOCAL_X[0];
      const p0y = pinFootY[0] + FOOT_OFFSET;
      const p1x = PIN_LOCAL_X[1];
      const p1y = pinFootY[1] + FOOT_OFFSET;
      const p2x = PIN_LOCAL_X[2];
      const p2y = pinFootY[2] + FOOT_OFFSET;
      let ptsStr;
      if (rankVisCount === 2) {
        const ex = lerp(p0x, p1x, rankBlend);
        const ey = lerp(p0y, p1y, rankBlend);
        ptsStr = p0x + ',' + p0y.toFixed(1) + ' ' + ex.toFixed(1) + ',' + ey.toFixed(1);
      } else {
        const ex = lerp(p1x, p2x, rankBlend);
        const ey = lerp(p1y, p2y, rankBlend);
        ptsStr =
          p0x +
          ',' +
          p0y.toFixed(1) +
          ' ' +
          p1x +
          ',' +
          p1y.toFixed(1) +
          ' ' +
          ex.toFixed(1) +
          ',' +
          ey.toFixed(1);
      }
      setAttr(refs.rankLine, 'points', ptsStr);
      setAttr(refs.rankLine, 'stroke', rankStroke);
      setAttr(refs.rankLine, 'stroke-dashoffset', rankDashOffset.toFixed(1));
      setAttr(refs.rankLine, 'opacity', rankOpacity.toFixed(2));
    }
  }

  function applyStemsHighlight(activeFlags, accentMode) {
    for (let i = 0; i < DATA.length; i++) {
      const isAct = activeFlags[i] > 0.5;
      if (isAct && accentMode) {
        setAttr(refs.stemsArr[i], 'stroke', 'var(--sk-accent)');
        setAttr(refs.dotsArr[i], 'r', DOT_R_ACTIVE);
        setAttr(refs.dotsArr[i], 'fill', 'var(--sk-accent)');
        setAttr(refs.dotCoresArr[i], 'fill', 'var(--sk-card)');
      } else if (isAct && !accentMode) {
        setAttr(refs.stemsArr[i], 'stroke', 'var(--sk-blue-mid)');
        setAttr(refs.dotsArr[i], 'r', DOT_R_ACTIVE);
        setAttr(refs.dotsArr[i], 'fill', 'var(--sk-blue-mid)');
        setAttr(refs.dotCoresArr[i], 'fill', 'var(--sk-card)');
      } else {
        setAttr(refs.stemsArr[i], 'stroke', 'var(--sk-blue-line)');
        setAttr(refs.dotsArr[i], 'r', DOT_R_IDLE);
        setAttr(refs.dotsArr[i], 'fill', 'var(--sk-pale)');
        setAttr(refs.dotCoresArr[i], 'fill', 'var(--sk-blue-mid)');
      }
    }
  }

  function computeStampCycle(cyT, cycleLen, holdEnd, t, showAccentOnStamp) {
    const res = {
      dx: 0,
      pinY: [LIFT_FOOT_Y, LIFT_FOOT_Y, LIFT_FOOT_Y],
      pinTip: ['var(--sk-pale-border)', 'var(--sk-pale-border)', 'var(--sk-pale-border)'],
      activeFlags: [0, 0, 0, 0, 0, 0],
      rankVisCount: 0,
      rankBlend: 0,
      rankOpacity: 0,
      nozzleActive: false,
      stackAlpha: [0, 0, 0, 0],
      stackBump: [0, 0, 0, 0],
      flyIdx: -1,
      flyU: 0,
      flyTargetY: STACK_CY[0],
      flyOriginX: NOZZLE_LOCAL_X,
      slotPulse: 0,
      barsBump: 0,
    };

    const stampingEnd = NUM_TRIPLES * BEAT_DUR; // 5.40 s

    if (cyT < stampingEnd) {
      const g = Math.min(NUM_TRIPLES - 1, Math.floor(cyT / BEAT_DUR));
      const beatT = cyT - g * BEAT_DUR;
      const tr = TRIPLES[g];
      const prevTr = g > 0 ? TRIPLES[g - 1] : null;
      const tipCol = showAccentOnStamp ? 'var(--sk-accent)' : 'var(--sk-blue-line)';

      // Already-stacked tokens from earlier triples stay visible
      for (let k = 0; k < g; k++) {
        res.stackAlpha[k] = 1;
      }

      let dropStarts;
      let dropDur;
      let flyStart;
      let flyDur;

      if (g === 0) {
        res.dx = dxForTriple(0);
        dropStarts = [0.06, 0.11, 0.16];
        dropDur = 0.22;
        flyStart = 0.42;
        flyDur = 0.62;
      } else {
        const retractDur = 0.18;
        const slideStart = 0.14;
        const slideEnd = 0.46;
        const slideU = clamp01((beatT - slideStart) / (slideEnd - slideStart));
        res.dx = lerp(dxForTriple(g - 1), dxForTriple(g), easeInOutCubic(slideU));
        dropStarts = [0.46, 0.51, 0.56];
        dropDur = 0.20;
        flyStart = 0.78;
        flyDur = 0.52;

        if (beatT < slideStart) {
          // Retract from previous triple
          const retU = easeInOutCubic(beatT / retractDur);
          for (let k = 0; k < 3; k++) {
            res.pinY[k] = lerp(prevTr.contactY[k], LIFT_FOOT_Y, retU);
          }
        } else if (beatT < dropStarts[0]) {
          // Finish lifting during early slide
          const retU = easeInOutCubic(clamp01(beatT / retractDur));
          for (let k = 0; k < 3; k++) {
            res.pinY[k] = lerp(prevTr.contactY[k], LIFT_FOOT_Y, retU);
          }
        }
      }

      // Apply staggered pin drops once drop starts
      if (beatT >= dropStarts[0]) {
        let hitCount = 0;
        for (let k = 0; k < 3; k++) {
          const u = clamp01((beatT - dropStarts[k]) / dropDur);
          const d = dropProgress(u);
          res.pinY[k] = lerp(LIFT_FOOT_Y, tr.contactY[k], d);
          if (u >= 0.65) {
            res.activeFlags[g + k] = 1;
            res.pinTip[k] = tipCol;
            hitCount += 1;
          }
        }
        if (hitCount === 1) {
          res.rankVisCount = 2;
          res.rankBlend = clamp01((beatT - dropStarts[1]) / (dropDur * 0.72));
          res.rankOpacity = 1;
        } else if (hitCount === 2) {
          res.rankVisCount = 3;
          res.rankBlend = clamp01((beatT - dropStarts[2]) / (dropDur * 0.72));
          res.rankOpacity = 1;
        } else if (hitCount === 3) {
          res.rankVisCount = 3;
          res.rankBlend = 1;
          res.rankOpacity = 1;
        }
      }

      // Token release and parabolic flight into Slot 0
      if (beatT >= flyStart && beatT < flyStart + flyDur) {
        const fu = clamp01((beatT - flyStart) / flyDur);
        res.flyIdx = g;
        res.flyU = fu;
        res.flyTargetY = STACK_CY[g];
        res.flyOriginX = NOZZLE_LOCAL_X + dxForTriple(g);
        res.nozzleActive = fu < 0.25;
      } else if (beatT >= flyStart + flyDur) {
        res.stackAlpha[g] = 1;
        const settle = clamp01((beatT - (flyStart + flyDur)) / 0.25);
        const bounce = Math.sin(settle * Math.PI) * (1 - settle);
        res.stackBump[g] = bounce * 3.0;
        res.barsBump = bounce * 2.5;
        res.slotPulse = bounce;
      }
    } else if (cyT < holdEnd) {
      // Finished state hold (>= 2.75 s)
      const lastTr = TRIPLES[NUM_TRIPLES - 1];
      res.dx = dxForTriple(NUM_TRIPLES - 1);
      for (let k = 0; k < 3; k++) {
        res.pinY[k] = lastTr.contactY[k];
        res.pinTip[k] = showAccentOnStamp ? 'var(--sk-accent)' : 'var(--sk-blue-line)';
        res.activeFlags[NUM_TRIPLES - 1 + k] = 1;
      }
      res.rankVisCount = 3;
      res.rankBlend = 1;
      res.rankOpacity = 1;
      for (let k = 0; k < NUM_TRIPLES; k++) {
        res.stackAlpha[k] = 1;
      }
      res.slotPulse = 0.25 + 0.25 * Math.sin(t * 2.4);
    } else {
      // Smooth return glide to Triple 0 (0.85 s) for zero-jump loop wrap
      const rT = cyT - holdEnd;
      const rDur = cycleLen - holdEnd; // 0.85 s
      const lastTr = TRIPLES[NUM_TRIPLES - 1];
      const retU = easeInOutCubic(clamp01(rT / 0.22));
      const slideU = easeInOutCubic(clamp01((rT - 0.12) / (rDur - 0.14)));
      const fadeU = clamp01((rT - 0.22) / 0.48);

      res.dx = lerp(dxForTriple(NUM_TRIPLES - 1), dxForTriple(0), slideU);
      for (let k = 0; k < 3; k++) {
        res.pinY[k] = lerp(lastTr.contactY[k], LIFT_FOOT_Y, retU);
      }
      for (let k = 0; k < NUM_TRIPLES; k++) {
        res.stackAlpha[k] = 1 - fadeU;
      }
    }

    return res;
  }

  function applyTokens(stackAlpha, stackBump, flyIdx, flyU, flyOriginX, flyTargetY) {
    for (let k = 0; k < NUM_TRIPLES; k++) {
      const a = clamp01(stackAlpha[k]);
      setAttr(refs.stackTokens[k], 'opacity', a.toFixed(2));
      if (a > 0.01) {
        const y = STACK_CY[k] - (stackBump ? stackBump[k] : 0);
        setAttr(refs.stackTokens[k], 'transform', 'translate(' + SLOT0_X + ' ' + y.toFixed(2) + ')');
      }
    }
    for (let k = 0; k < NUM_TRIPLES; k++) {
      if (k === flyIdx) {
        let fx;
        let fy;
        let sx = 1;
        let sy = 1;
        let op = 1;
        if (flyU < 0.78) {
          const u = easeInOutCubic(flyU / 0.78);
          fx = cubicPt(flyOriginX, flyOriginX, SLOT0_X, SLOT0_X, u);
          fy = cubicPt(NOZZLE_Y, 455, 565, SLOT0_MOUTH_Y, u);
        } else {
          const q = (flyU - 0.78) / 0.22;
          const e = q * q;
          fx = SLOT0_X;
          fy = lerp(SLOT0_MOUTH_Y, flyTargetY, e);
          sx = lerp(1.0, 1.38, e);
          sy = lerp(1.0, 0.36, e);
          op = lerp(1, 0.7, q);
        }
        setAttr(
          refs.flyTokens[k],
          'transform',
          'translate(' + fx.toFixed(1) + ' ' + fy.toFixed(1) + ') scale(' + sx.toFixed(2) + ' ' + sy.toFixed(2) + ')'
        );
        setAttr(refs.flyTokens[k], 'opacity', op.toFixed(2));
      } else {
        setAttr(refs.flyTokens[k], 'opacity', '0');
      }
    }
  }

  function applyConduitAndRecorder(
    conduitStroke,
    conduitDashOffset,
    beadsState,
    linkBeadProgress,
    pText,
    pAccent,
    hText,
    hAccent
  ) {
    setAttr(refs.conduit, 'stroke', conduitStroke);
    setAttr(refs.conduit, 'stroke-dashoffset', conduitDashOffset.toFixed(1));

    for (let i = 0; i < NUM_TRIPLES; i++) {
      const b = beadsState[i];
      if (b && b.active) {
        const pt = sampleConduit(b.u);
        setAttr(refs.flowBeads[i], 'cx', pt.x.toFixed(1));
        setAttr(refs.flowBeads[i], 'cy', pt.y.toFixed(1));
        setAttr(refs.flowBeads[i], 'opacity', b.opacity.toFixed(2));
      } else {
        setAttr(refs.flowBeads[i], 'opacity', '0');
      }
    }

    if (linkBeadProgress >= 0 && linkBeadProgress <= 1) {
      setAttr(refs.linkBead, 'cy', lerp(PIPE_LINK_Y0, PIPE_LINK_Y1, linkBeadProgress).toFixed(1));
      setAttr(refs.linkBead, 'opacity', '1');
    } else {
      setAttr(refs.linkBead, 'opacity', '0');
    }

    setText(refs.fracText, pText);
    setAttr(refs.fracWindow, 'stroke', pAccent ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
    setAttr(refs.fracWindow, 'stroke-width', pAccent ? '3.8' : '2.5');

    setText(refs.hText, hText);
    setAttr(refs.hWindow, 'stroke', hAccent ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
    setAttr(refs.hWindow, 'stroke-width', hAccent ? '3.8' : '2.5');
  }

  function emptyBeads() {
    return [
      { active: false, u: 0, opacity: 0 },
      { active: false, u: 0, opacity: 0 },
      { active: false, u: 0, opacity: 0 },
      { active: false, u: 0, opacity: 0 },
    ];
  }

  function computeFlowBeads(cyT, startTimes, travelDur) {
    const out = emptyBeads();
    let anyActive = false;
    for (let i = 0; i < NUM_TRIPLES; i++) {
      const local = cyT - startTimes[i];
      if (local >= 0 && local < travelDur) {
        const u = local / travelDur;
        const fadeIn = clamp01(u / 0.08);
        const fadeOut = clamp01((1 - u) / 0.06);
        out[i] = { active: true, u: u, opacity: Math.min(fadeIn, fadeOut) };
        anyActive = true;
      }
    }
    return { beads: out, anyActive: anyActive };
  }

  function renderFrame(step, localT, t) {
    const isTransitioning = transActive && localT < GLIDE_DUR;

    if (step === 1) {
      // Step 1: Stamp advances across all 4 triples, fills Slot 0, formula stays "–"
      const adjT = transActive ? Math.max(0, localT - GLIDE_DUR) : localT;
      if (isTransitioning) {
        const u = easeInOutCubic(localT / GLIDE_DUR);
        const dx = lerp(transFromDx, dxForTriple(0), u);
        const pinY = [
          lerp(transFromPinY[0], LIFT_FOOT_Y, u),
          lerp(transFromPinY[1], LIFT_FOOT_Y, u),
          lerp(transFromPinY[2], LIFT_FOOT_Y, u),
        ];
        const stackA = [
          lerp(transFromStack[0], 0, u),
          lerp(transFromStack[1], 0, u),
          lerp(transFromStack[2], 0, u),
          lerp(transFromStack[3], 0, u),
        ];
        applyCarriageKinematics(dx);
        applyPinsAndRankLine(
          pinY,
          ['var(--sk-pale-border)', 'var(--sk-pale-border)', 'var(--sk-pale-border)'],
          0,
          0,
          'var(--sk-accent)',
          -18 * t,
          0
        );
        applyStemsHighlight([0, 0, 0, 0, 0, 0], true);
        setAttr(refs.nozzle, 'fill', 'var(--sk-accent-soft)');
        applyTokens(stackA, null, -1, 0, NOZZLE_LOCAL_X, STACK_CY[0]);
        setAttr(refs.slot0Rim, 'stroke', 'var(--sk-accent)');
        setAttr(refs.slot0Rim, 'stroke-width', '3.5');
        setAttr(refs.slot0Bars, 'transform', 'translate(0 0)');
        setAttr(refs.slot0LabelPlate, 'stroke', 'var(--sk-blue-line)');
        applyConduitAndRecorder(
          'var(--sk-pale-border)',
          0,
          emptyBeads(),
          -1,
          'p = –',
          false,
          'H = –',
          false
        );
        lastDx = dx;
        lastPinY = pinY;
        lastStackAlpha = stackA;
        return;
      }

      const cyT = adjT % STEP1_CYCLE;
      const st = computeStampCycle(cyT, STEP1_CYCLE, STEP1_HOLD_END, t, true);

      applyCarriageKinematics(st.dx);
      applyPinsAndRankLine(
        st.pinY,
        st.pinTip,
        st.rankVisCount,
        st.rankBlend,
        'var(--sk-accent)',
        -18 * t,
        st.rankOpacity
      );
      applyStemsHighlight(st.activeFlags, true);
      setAttr(refs.nozzle, 'fill', st.nozzleActive ? 'var(--sk-accent)' : 'var(--sk-accent-soft)');
      applyTokens(st.stackAlpha, st.stackBump, st.flyIdx, st.flyU, st.flyOriginX, st.flyTargetY);
      setAttr(refs.slot0Rim, 'stroke', 'var(--sk-accent)');
      setAttr(refs.slot0Rim, 'stroke-width', (3.5 + st.slotPulse * 1.1).toFixed(2));
      setAttr(refs.slot0Bars, 'transform', 'translate(0 ' + (-st.barsBump).toFixed(2) + ')');
      setAttr(refs.slot0LabelPlate, 'stroke', st.slotPulse > 0.35 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');

      // Quiet conduit, uncalculated results
      applyConduitAndRecorder(
        'var(--sk-pale-border)',
        -8 * t,
        emptyBeads(),
        -1,
        'p = –',
        false,
        'H = –',
        false
      );

      lastDx = st.dx;
      lastPinY = st.pinY.slice();
      lastStackAlpha = st.stackAlpha.slice();
      return;
    }

    if (step === 2) {
      // Step 2: Full record passed on Triple 3; fraction flows along conduit to p, then H = 0 bit
      const lastTr = TRIPLES[NUM_TRIPLES - 1];
      const targetDx = dxForTriple(NUM_TRIPLES - 1);
      const glideU = isTransitioning ? easeInOutCubic(localT / GLIDE_DUR) : 1;
      const dx = isTransitioning ? lerp(transFromDx, targetDx, glideU) : targetDx;
      const pinY = isTransitioning
        ? [
            lerp(transFromPinY[0], lastTr.contactY[0], glideU),
            lerp(transFromPinY[1], lastTr.contactY[1], glideU),
            lerp(transFromPinY[2], lastTr.contactY[2], glideU),
          ]
        : lastTr.contactY;
      const stackA = isTransitioning
        ? [
            lerp(transFromStack[0], 1, Math.min(1, localT / 0.3)),
            lerp(transFromStack[1], 1, Math.min(1, localT / 0.3)),
            lerp(transFromStack[2], 1, Math.min(1, localT / 0.3)),
            lerp(transFromStack[3], 1, Math.min(1, localT / 0.3)),
          ]
        : [1, 1, 1, 1];

      // Pins sit calmly in blue so orange focuses on the fraction flow and recorder
      applyCarriageKinematics(dx);
      applyPinsAndRankLine(
        pinY,
        ['var(--sk-blue-line)', 'var(--sk-blue-line)', 'var(--sk-blue-line)'],
        3,
        1,
        'var(--sk-blue-line)',
        -10 * t,
        isTransitioning ? glideU : 0.72
      );
      applyStemsHighlight([0, 0, 0, 1, 1, 1], false);
      setAttr(refs.nozzle, 'fill', 'var(--sk-pale)');
      applyTokens(stackA, null, -1, 0, NOZZLE_LOCAL_X, STACK_CY[0]);
      setAttr(refs.slot0Bars, 'transform', 'translate(0 0)');

      const cycleIdx = Math.floor(localT / STEP2_CYCLE);
      const cyT = localT % STEP2_CYCLE;
      const firstPass = cycleIdx === 0;

      const starts = [0.35, 0.75, 1.15, 1.55];
      const travelDur = 1.30;
      const flow = computeFlowBeads(cyT, starts, travelDur);

      let arrivedCount = 0;
      for (let i = 0; i < NUM_TRIPLES; i++) {
        if (cyT >= starts[i] + travelDur) arrivedCount += 1;
      }

      let pText = FINAL_P_TEXT;
      let hText = FINAL_H_TEXT;
      let pAccent = false;
      let hAccent = false;
      let linkProgress = -1;

      if (firstPass) {
        if (arrivedCount === 0) {
          pText = 'p = –';
        } else if (cyT < 3.35) {
          pText = 'p = ' + arrivedCount + '/' + FULL_STATS.total;
          pAccent = true;
        } else {
          pText = FINAL_P_TEXT;
          pAccent = cyT < 3.85;
        }
        if (cyT >= 3.35 && cyT <= 3.85) {
          linkProgress = clamp01((cyT - 3.35) / 0.5);
        }
        if (cyT < 3.85) {
          hText = 'H = –';
        } else {
          hText = FINAL_H_TEXT;
          hAccent = true;
        }
      } else {
        // Subsequent cycles keep final results steadily readable while beads refresh the path
        if (cyT >= 1.65 && cyT < 3.35) pAccent = true;
        if (cyT >= 3.35 && cyT <= 3.85) {
          linkProgress = clamp01((cyT - 3.35) / 0.5);
          pAccent = true;
        }
        if (cyT >= 3.85) hAccent = true;
      }

      const conduitActive = flow.anyActive || (cyT >= 0.30 && cyT < 2.95);
      const slotGlow = cyT >= 0.25 && cyT < 2.0 ? 0.65 + 0.35 * Math.sin(cyT * 8) : 0.2;
      setAttr(refs.slot0Rim, 'stroke', 'var(--sk-accent)');
      setAttr(refs.slot0Rim, 'stroke-width', (3.5 + slotGlow).toFixed(2));
      setAttr(refs.slot0LabelPlate, 'stroke', cyT < 2.0 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');

      applyConduitAndRecorder(
        conduitActive ? 'var(--sk-accent)' : 'var(--sk-pale-border)',
        conduitActive ? -46 * t : -16 * t,
        flow.beads,
        linkProgress,
        pText,
        pAccent,
        hText,
        hAccent
      );

      lastDx = dx;
      lastPinY = pinY.slice();
      lastStackAlpha = stackA.slice();
      return;
    }

    // Step 3 (Remember): Continuous replay of triples feeding the same slot while p = 1 and H = 0 bit hold
    const adjT3 = transActive ? Math.max(0, localT - GLIDE_DUR) : localT;
    if (isTransitioning) {
      const u = easeInOutCubic(localT / GLIDE_DUR);
      const dx = lerp(transFromDx, dxForTriple(0), u);
      const pinY = [
        lerp(transFromPinY[0], LIFT_FOOT_Y, u),
        lerp(transFromPinY[1], LIFT_FOOT_Y, u),
        lerp(transFromPinY[2], LIFT_FOOT_Y, u),
      ];
      const stackA = [
        lerp(transFromStack[0], 0, u),
        lerp(transFromStack[1], 0, u),
        lerp(transFromStack[2], 0, u),
        lerp(transFromStack[3], 0, u),
      ];
      applyCarriageKinematics(dx);
      applyPinsAndRankLine(
        pinY,
        ['var(--sk-pale-border)', 'var(--sk-pale-border)', 'var(--sk-pale-border)'],
        0,
        0,
        'var(--sk-accent)',
        -18 * t,
        0
      );
      applyStemsHighlight([0, 0, 0, 0, 0, 0], true);
      setAttr(refs.nozzle, 'fill', 'var(--sk-accent-soft)');
      applyTokens(stackA, null, -1, 0, NOZZLE_LOCAL_X, STACK_CY[0]);
      setAttr(refs.slot0Rim, 'stroke', 'var(--sk-accent)');
      setAttr(refs.slot0Rim, 'stroke-width', '3.5');
      setAttr(refs.slot0Bars, 'transform', 'translate(0 0)');
      setAttr(refs.slot0LabelPlate, 'stroke', 'var(--sk-blue-line)');
      applyConduitAndRecorder(
        'var(--sk-pale-border)',
        -16 * t,
        emptyBeads(),
        -1,
        FINAL_P_TEXT,
        false,
        FINAL_H_TEXT,
        false
      );
      lastDx = dx;
      lastPinY = pinY;
      lastStackAlpha = stackA;
      return;
    }

    const cyT3 = adjT3 % STEP3_CYCLE;
    const st3 = computeStampCycle(cyT3, STEP3_CYCLE, STEP3_HOLD_END, t, true);

    applyCarriageKinematics(st3.dx);
    applyPinsAndRankLine(
      st3.pinY,
      st3.pinTip,
      st3.rankVisCount,
      st3.rankBlend,
      'var(--sk-accent)',
      -18 * t,
      st3.rankOpacity
    );
    applyStemsHighlight(st3.activeFlags, true);
    setAttr(refs.nozzle, 'fill', st3.nozzleActive ? 'var(--sk-accent)' : 'var(--sk-accent-soft)');
    applyTokens(st3.stackAlpha, st3.stackBump, st3.flyIdx, st3.flyU, st3.flyOriginX, st3.flyTargetY);
    setAttr(refs.slot0Rim, 'stroke', 'var(--sk-accent)');
    setAttr(refs.slot0Rim, 'stroke-width', (3.5 + st3.slotPulse * 1.1).toFixed(2));
    setAttr(refs.slot0Bars, 'transform', 'translate(0 ' + (-st3.barsBump).toFixed(2) + ')');
    setAttr(refs.slot0LabelPlate, 'stroke', st3.slotPulse > 0.35 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');

    // During the hold (5.40..8.15), send the 4 fraction beads down the conduit to confirm H = 0 bit
    const flow3 = computeFlowBeads(cyT3, [5.45, 5.70, 5.95, 6.20], 0.95);
    const linkP3 = cyT3 >= 7.15 && cyT3 <= 7.48 ? clamp01((cyT3 - 7.15) / 0.33) : -1;
    const pAcc3 = cyT3 >= 6.40 && cyT3 < 7.22;
    const hAcc3 = cyT3 >= 7.15 && cyT3 < STEP3_HOLD_END;

    applyConduitAndRecorder(
      flow3.anyActive ? 'var(--sk-accent)' : 'var(--sk-pale-border)',
      flow3.anyActive ? -46 * t : -16 * t,
      flow3.beads,
      linkP3,
      FINAL_P_TEXT,
      pAcc3,
      FINAL_H_TEXT,
      hAcc3
    );

    lastDx = st3.dx;
    lastPinY = st3.pinY.slice();
    lastStackAlpha = st3.stackAlpha.slice();
  }

  Scene.register(SLIDE_ID, {
    setup: function (api) {
      const slide = api.slide;
      attrCache = new WeakMap();
      refs = {
        grid: q(slide, 'grid'),
        yticks: q(slide, 'yticks'),
        xticks: q(slide, 'xticks'),
        stems: q(slide, 'stems'),
        flow: q(slide, 'flow'),
        tokens: q(slide, 'tokens'),
        belt: q(slide, 'belt'),
        pulleyLeft: q(slide, 'pulley-left'),
        pulleyRight: q(slide, 'pulley-right'),
        conduit: q(slide, 'conduit'),
        slot0Rim: q(slide, 'slot-0-rim'),
        slot0Bars: q(slide, 'slot-0-bars'),
        slot0LabelPlate: q(slide, 'slot-0-label-plate'),
        fracWindow: q(slide, 'frac-window'),
        fracText: q(slide, 'frac-text'),
        hWindow: q(slide, 'h-window'),
        hText: q(slide, 'h-text'),
        stamp: q(slide, 'stamp'),
        rankLine: q(slide, 'rank-line'),
        pins: [q(slide, 'pin-1'), q(slide, 'pin-2'), q(slide, 'pin-3')],
        pinTips: [q(slide, 'pin-1-tip'), q(slide, 'pin-2-tip'), q(slide, 'pin-3-tip')],
        nozzle: q(slide, 'nozzle'),
        rollers: [q(slide, 'roller-1'), q(slide, 'roller-2'), q(slide, 'roller-3')],
      };

      buildStaticDataParts();

      currentStep = 1;
      prevStep = 0;
      lastDx = 0;
      lastPinY = [LIFT_FOOT_Y, LIFT_FOOT_Y, LIFT_FOOT_Y];
      lastStackAlpha = [0, 0, 0, 0];
      transActive = false;

      // Render frame t = 0 immediately so data and apparatus are visible at opening
      renderFrame(currentStep, 0, 0);
    },

    step: function (n) {
      const next = Math.max(1, Math.min(3, Math.round(Number(n) || 1)));
      if (prevStep > 0 && prevStep !== next) {
        transFromDx = lastDx;
        transFromPinY = lastPinY.slice();
        transFromStack = lastStackAlpha.slice();
        transActive = true;
      } else if (prevStep === 0) {
        transActive = false;
      }
      prevStep = next;
      currentStep = next;
    },

    draw: function (api, t) {
      if (!refs) return;
      if (prevStep === 0) prevStep = currentStep;
      const stepStart = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      const localT = Math.max(0, t - stepStart);
      renderFrame(currentStep, localT, t);
    },

    dispose: function () {
      refs = null;
      attrCache = new WeakMap();
      currentStep = 1;
      prevStep = 0;
      transActive = false;
    },
  });
})();
