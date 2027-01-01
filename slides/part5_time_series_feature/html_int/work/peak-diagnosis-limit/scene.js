Scene.register('peak-diagnosis-limit', {
  _state: null,

  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api && api.slide ? api.slide : document;
    const q = (id) => root.querySelector('#' + id);

    const svg = q('peak-diagnosis-limit-svg');
    if (!svg) return;

    const PLOT_LEFT = 278;
    const ZERO_Y = 368;
    const X_STEP = 2;
    const Y_SCALE = 11;
    const MAX_SAMPLES = 600;
    const SWEEP_MAX_IDX = 543; // x = 1364 -> caliper head right edge 1492, 20 px clear of +6 badge (1512)
    const RAIL_POS = 6;
    const RAIL_NEG = -6;
    const RAIL_POS_Y = 302;
    const RAIL_NEG_Y = 434;
    const RAIL_EPS = 1e-4;
    const TRAY_LEFT = 634;
    const TRAY_RIGHT = 1322;
    const TRAY_CY = 588;
    const POS_CHIP_W = 54;
    const NEG_CHIP_W = 68;
    const CHIP_H = 46;
    const MAX_TAGS_PER_RAIL = 5;
    const MAX_DOTS_PER_RAIL = 40;
    const REST_IDX = 50;
    const WHEEL_RADIUS = 8;
    const CALIPER_REST_X = PLOT_LEFT + REST_IDX * X_STEP; // 378

    // Cycle timing: 9.6 s total, 2.95 s finished hold after last tag lands, 0.9 s smooth rewind
    const SWEEP_DUR = 5.2;
    const DROP_DUR = 0.55;
    const HOLD_END = 8.7;
    const REWIND_DUR = 0.9;
    const CYCLE_DUR = HOLD_END + REWIND_DUR; // 9.6 s
    const SWEEP_TAIL = 0.08;
    const STEP_TRANS_DUR = 0.45;
    const RAIL_FADE_DUR = 0.4;
    const GUIDE_DUR = 0.78;
    const RING_DUR = 0.55;
    const DOT_POP_DUR = 0.16;

    const xOf = (i) => PLOT_LEFT + i * X_STEP;
    const yOf = (v) => ZERO_Y - v * Y_SCALE;

    const mk = (tag, attrs, parent) => {
      const node = document.createElementNS(NS, tag);
      if (attrs) {
        const keys = Object.keys(attrs);
        for (let k = 0; k < keys.length; k++) {
          node.setAttribute(keys[k], String(attrs[keys[k]]));
        }
      }
      if (parent) parent.appendChild(node);
      return node;
    };

    const setCached = (item, attr, val) => {
      const s = String(val);
      if (item.cache[attr] !== s) {
        item.cache[attr] = s;
        item.el.setAttribute(attr, s);
      }
    };

    const setTextCached = (item, txt) => {
      if (item.text !== txt) {
        item.text = txt;
        item.el.textContent = txt;
      }
    };

    const wrap = (el) => (el ? { el, cache: Object.create(null), text: el.textContent } : null);

    // Clear previous dynamic output if setup runs more than once
    const oldOverlays = q('peak-diagnosis-limit-rail-overlays');
    if (oldOverlays && oldOverlays.parentNode) oldOverlays.parentNode.removeChild(oldOverlays);
    const oldDots = q('peak-diagnosis-limit-hit-dots');
    if (oldDots && oldDots.parentNode) oldDots.parentNode.removeChild(oldDots);
    const oldTray = q('peak-diagnosis-limit-tray-tags');
    if (oldTray && oldTray.parentNode) oldTray.parentNode.removeChild(oldTray);

    const xTicksG = q('peak-diagnosis-limit-x-ticks');
    const rulerTicksTopG = q('peak-diagnosis-limit-ruler-ticks-top');
    const rulerTicksBotG = q('peak-diagnosis-limit-ruler-ticks-bot');
    const flatTopsG = q('peak-diagnosis-limit-flat-tops');
    if (xTicksG) xTicksG.textContent = '';
    if (rulerTicksTopG) rulerTicksTopG.textContent = '';
    if (rulerTicksBotG) rulerTicksBotG.textContent = '';
    if (flatTopsG) flatTopsG.textContent = '';

    // 1. Populate minor X-axis ticks (every 50 samples, skipping major ticks 1, 200, 400, 600)
    if (xTicksG) {
      let d = '';
      for (let s = 50; s < 600; s += 50) {
        if (s === 200 || s === 400) continue;
        const x = xOf(s - 1);
        d += 'M' + x + ' 478V484';
      }
      mk('path', {
        d,
        fill: 'none',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2',
        'stroke-linecap': 'round',
      }, xTicksG);
    }

    // 2. Populate fine steel-ruler graduations on both ±6 rulers
    if (rulerTicksTopG) {
      let dMinor = '';
      let dMajor = '';
      for (let s = 10; s < 600; s += 10) {
        const x = xOf(s - 1);
        if (s % 50 === 0) {
          dMajor += 'M' + x + ' 302V292';
        } else {
          dMinor += 'M' + x + ' 302V296';
        }
      }
      mk('path', { d: dMinor, fill: 'none', stroke: 'var(--sk-blue-line)', 'stroke-width': '1.5' }, rulerTicksTopG);
      mk('path', { d: dMajor, fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': '2' }, rulerTicksTopG);
    }

    if (rulerTicksBotG) {
      let dMinor = '';
      let dMajor = '';
      for (let s = 10; s < 600; s += 10) {
        const x = xOf(s - 1);
        if (s % 50 === 0) {
          dMajor += 'M' + x + ' 434V444';
        } else {
          dMinor += 'M' + x + ' 434V440';
        }
      }
      mk('path', { d: dMinor, fill: 'none', stroke: 'var(--sk-blue-line)', 'stroke-width': '1.5' }, rulerTicksBotG);
      mk('path', { d: dMajor, fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': '2' }, rulerTicksBotG);
    }

    // Reference existing scene elements
    const sweepVeilEl = q('peak-diagnosis-limit-sweep-veil');
    const traceEl = q('peak-diagnosis-limit-signal-trace');
    const dropGuideEl = q('peak-diagnosis-limit-drop-guide');
    const caliperEl = q('peak-diagnosis-limit-caliper');
    const cursorLineEl = q('peak-diagnosis-limit-cursor-line');
    const topJawEl = q('peak-diagnosis-limit-caliper-top-active');
    const botJawEl = q('peak-diagnosis-limit-caliper-bot-active');
    const wheelEl = q('peak-diagnosis-limit-caliper-wheel');
    const caliperValEl = q('peak-diagnosis-limit-caliper-value');
    const hitRingEl = q('peak-diagnosis-limit-hit-ring');
    const dropTagEl = q('peak-diagnosis-limit-drop-tag');
    const clipboardEl = q('peak-diagnosis-limit-inspector-clipboard');
    const badgePosG = q('peak-diagnosis-limit-badge-pos6');
    const badgeNegG = q('peak-diagnosis-limit-badge-neg6');

    if (dropTagEl) dropTagEl.setAttribute('opacity', '0');

    // Insert rail overlay lines & hit dots just BEFORE the caliper so caliper sweeps cleanly on top
    const overlaysG = mk('g', { id: 'peak-diagnosis-limit-rail-overlays' });
    const dotsG = mk('g', { id: 'peak-diagnosis-limit-hit-dots' });
    const art = q('peak-diagnosis-limit-art');
    art.insertBefore(overlaysG, caliperEl);
    art.insertBefore(dotsG, caliperEl);

    const posOverlayEl = mk('line', {
      x1: PLOT_LEFT,
      y1: RAIL_POS_Y,
      x2: PLOT_LEFT + 1200,
      y2: RAIL_POS_Y,
      stroke: 'var(--sk-accent)',
      'stroke-width': '5',
      'stroke-linecap': 'round',
      opacity: '0',
    }, overlaysG);

    const negOverlayEl = mk('line', {
      x1: PLOT_LEFT,
      y1: RAIL_NEG_Y,
      x2: PLOT_LEFT + 1200,
      y2: RAIL_NEG_Y,
      stroke: 'var(--sk-accent)',
      'stroke-width': '5',
      'stroke-linecap': 'round',
      opacity: '0',
    }, overlaysG);

    // Append tray tag container at top Z-layer so tags always render above the static tray background
    const trayTagsG = mk('g', { id: 'peak-diagnosis-limit-tray-tags' }, q('peak-diagnosis-limit-art'));

    // 3. Read Signals.clipped (no invented fallback data)
    const raw = (typeof Signals !== 'undefined' && Signals && Signals.clipped) ? Signals.clipped : null;
    const hasData = !!(raw && raw.length > 0);
    const nSamples = hasData ? Math.min(MAX_SAMPLES, raw.length) : 0;
    const data = hasData ? new Float64Array(nSamples) : null;

    if (hasData) {
      let pathD = '';
      for (let i = 0; i < nSamples; i++) {
        const v = raw[i];
        data[i] = v;
        pathD += (i === 0 ? 'M' : 'L') + xOf(i).toFixed(1) + ' ' + yOf(v).toFixed(1);
      }
      if (traceEl) traceEl.setAttribute('d', pathD);
    } else if (traceEl) {
      traceEl.setAttribute('d', '');
    }

    // Helper: contiguous runs hitting exact rail value
    const findRuns = (target, maxIdx) => {
      const runs = [];
      if (!hasData) return runs;
      const limit = Math.min(nSamples, maxIdx);
      let i = 0;
      while (i < limit) {
        if (Math.abs(data[i] - target) < RAIL_EPS) {
          const start = i;
          while (i + 1 < limit && Math.abs(data[i + 1] - target) < RAIL_EPS) i++;
          const end = i;
          runs.push({
            start,
            end,
            len: end - start + 1,
            sampleIdx: Math.floor((start + end) / 2),
            value: target,
          });
        }
        i++;
      }
      return runs;
    };

    const pickTagRuns = (runs, maxCount) => {
      if (runs.length === 0) return [];
      const longRuns = runs.filter((r) => r.len >= 2);
      const pool = longRuns.length >= Math.min(maxCount, 3) ? longRuns : runs;
      if (pool.length <= maxCount) return pool.slice();

      const minIdx = pool[0].sampleIdx;
      const maxIdx = pool[pool.length - 1].sampleIdx;
      const used = new Array(pool.length).fill(false);
      const chosen = [];

      for (let k = 0; k < maxCount; k++) {
        const target = maxCount === 1 ? minIdx : minIdx + (k / (maxCount - 1)) * (maxIdx - minIdx);
        let bestIdx = -1;
        let bestScore = Infinity;
        for (let j = 0; j < pool.length; j++) {
          if (used[j]) continue;
          const cand = pool[j];
          let score = Math.abs(cand.sampleIdx - target) - Math.min(cand.len, 6) * 1.5;
          for (let c = 0; c < chosen.length; c++) {
            if (Math.abs(cand.sampleIdx - chosen[c].sampleIdx) < 36) {
              score += 200;
              break;
            }
          }
          if (score < bestScore) {
            bestScore = score;
            bestIdx = j;
          }
        }
        if (bestIdx >= 0) {
          used[bestIdx] = true;
          chosen.push(pool[bestIdx]);
        }
      }
      chosen.sort((a, b) => a.sampleIdx - b.sampleIdx);
      return chosen;
    };

    const selectDotRuns = (allRuns, tagRuns, maxDots) => {
      const tagSet = new Set(tagRuns.map((r) => r.sampleIdx));
      if (allRuns.length <= maxDots) return allRuns.map((r) => ({ run: r, isTag: tagSet.has(r.sampleIdx) }));
      const kept = [];
      for (let i = 0; i < allRuns.length; i++) {
        if (tagSet.has(allRuns[i].sampleIdx)) kept.push({ run: allRuns[i], isTag: true });
      }
      const extras = allRuns.filter((r) => !tagSet.has(r.sampleIdx));
      extras.sort((a, b) => b.len - a.len);
      for (let i = 0; i < extras.length && kept.length < maxDots; i++) {
        kept.push({ run: extras[i], isTag: false });
      }
      kept.sort((a, b) => a.run.sampleIdx - b.run.sampleIdx);
      return kept;
    };

    const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
    const invSmoothEnd = (pos, tail) => {
      const p = clamp01(pos);
      const v = 1 / (1 - tail * 0.5);
      const knee = v * (1 - tail);
      if (p <= knee) return p / v;
      const rem = (p - knee) / (v * tail);
      return (1 - tail) + tail * (1 - Math.sqrt(Math.max(0, 1 - 2 * rem)));
    };
    const smoothEnd = (u, tail) => {
      const p = clamp01(u);
      const v = 1 / (1 - tail * 0.5);
      if (p <= 1 - tail) return v * p;
      const q = (p - (1 - tail)) / tail;
      return v * (1 - tail) + v * tail * (q - 0.5 * q * q);
    };

    const allPosRuns = findRuns(RAIL_POS, nSamples);
    const allNegRuns = findRuns(RAIL_NEG, nSamples);
    const sweepPosRuns = allPosRuns.filter((r) => r.sampleIdx <= SWEEP_MAX_IDX);
    const sweepNegRuns = allNegRuns.filter((r) => r.sampleIdx <= SWEEP_MAX_IDX);

    const posTagRuns = pickTagRuns(sweepPosRuns, MAX_TAGS_PER_RAIL);
    const negTagRuns = pickTagRuns(sweepNegRuns, MAX_TAGS_PER_RAIL);

    const computeBounds = (tagRuns) => {
      if (!tagRuns.length) return { start: REST_IDX, end: Math.min(SWEEP_MAX_IDX, 500) };
      const first = tagRuns[0].sampleIdx;
      const last = tagRuns[tagRuns.length - 1].sampleIdx;
      const start = Math.max(0, first - 22);
      const end = Math.min(SWEEP_MAX_IDX, Math.max(last, start + 180));
      return { start, end };
    };

    const posBounds = computeBounds(posTagRuns);
    const negBounds = computeBounds(negTagRuns);

    const tagHitTime = (run, bounds) => {
      const span = Math.max(1, bounds.end - bounds.start);
      const frac = clamp01((run.sampleIdx - bounds.start) / span);
      return SWEEP_DUR * invSmoothEnd(frac, SWEEP_TAIL);
    };

    // 4. Build flat-top cap bars inside #peak-diagnosis-limit-flat-tops (flush with ±6 steel edges)
    const buildBars = (runs, isPos) => {
      const items = [];
      if (!flatTopsG) return items;
      for (let i = 0; i < runs.length; i++) {
        const r = runs[i];
        const barW = Math.max(6, (r.end - r.start) * X_STEP + 4);
        const barX = xOf(r.start) - 2;
        const barY = isPos ? RAIL_POS_Y : RAIL_NEG_Y - 7;
        const rect = mk('rect', {
          x: barX.toFixed(1),
          y: barY,
          width: barW.toFixed(1),
          height: '7',
          rx: '2.5',
          fill: 'var(--sk-pale-border)',
        }, flatTopsG);
        items.push({
          el: rect,
          cache: { fill: 'var(--sk-pale-border)' },
          sampleIdx: r.sampleIdx,
          start: r.start,
          end: r.end,
        });
      }
      return items;
    };

    const posBars = buildBars(allPosRuns, true);
    const negBars = buildBars(allNegRuns, false);

    // 5. Build contact dots directly on the ±6 steel measurement edges
    const buildDots = (selected, railY) => {
      const items = [];
      for (let i = 0; i < selected.length; i++) {
        const entry = selected[i];
        const cx = xOf(entry.run.sampleIdx);
        const circle = mk('circle', {
          cx: cx.toFixed(1),
          cy: railY,
          r: '0',
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': entry.isTag ? '2.2' : '1.8',
          opacity: '0',
        }, dotsG);
        items.push({
          el: circle,
          cache: { r: '0', fill: 'var(--sk-blue-mid)', opacity: '0', 'stroke-width': entry.isTag ? '2.2' : '1.8' },
          sampleIdx: entry.run.sampleIdx,
          x: cx,
          targetR: entry.isTag ? 6 : 4,
          isTag: entry.isTag,
        });
      }
      return items;
    };

    const posDots = buildDots(selectDotRuns(sweepPosRuns, posTagRuns, MAX_DOTS_PER_RAIL), RAIL_POS_Y);
    const negDots = buildDots(selectDotRuns(sweepNegRuns, negTagRuns, MAX_DOTS_PER_RAIL), RAIL_NEG_Y);

    // 6. Compute horizontal positions inside Tag Tray slot (x = 634..1322, center y = 588)
    const nPos = posTagRuns.length;
    const nNeg = negTagRuns.length;
    const midGap = nPos > 0 && nNeg > 0 ? (nPos + nNeg >= 9 ? 16 : 20) : 0;
    const gapCount = Math.max(0, nPos - 1) + Math.max(0, nNeg - 1);
    const rawW = nPos * POS_CHIP_W + nNeg * NEG_CHIP_W + midGap;
    const availForGaps = (TRAY_RIGHT - TRAY_LEFT) - 22 - rawW;
    const chipGap = gapCount > 0 ? Math.max(5, Math.min(12, Math.floor(availForGaps / gapCount))) : 0;
    const totalRowW = rawW + gapCount * chipGap;
    const rowStartX = TRAY_LEFT + ((TRAY_RIGHT - TRAY_LEFT) - totalRowW) / 2;

    const posCenters = [];
    let cursorX = rowStartX;
    for (let i = 0; i < nPos; i++) {
      posCenters.push(cursorX + POS_CHIP_W / 2);
      cursorX += POS_CHIP_W + (i < nPos - 1 ? chipGap : 0);
    }
    const posRightEdge = cursorX;
    if (nPos > 0 && nNeg > 0) cursorX += midGap;
    const negLeftEdge = cursorX;
    const negCenters = [];
    for (let i = 0; i < nNeg; i++) {
      negCenters.push(cursorX + NEG_CHIP_W / 2);
      cursorX += NEG_CHIP_W + (i < nNeg - 1 ? chipGap : 0);
    }

    // Subtle hairline separating the +6 and -6 halves once Step 2 reveals both
    const dividerEl = (nPos > 0 && nNeg > 0)
      ? wrap(mk('line', {
          x1: ((posRightEdge + negLeftEdge) / 2).toFixed(1),
          y1: '570',
          x2: ((posRightEdge + negLeftEdge) / 2).toFixed(1),
          y2: '606',
          stroke: 'var(--sk-pale-border)',
          'stroke-width': '2.5',
          'stroke-linecap': 'round',
          opacity: '0',
        }, trayTagsG))
      : null;

    const buildChips = (runs, centers, bounds, isPos) => {
      const w = isPos ? POS_CHIP_W : NEG_CHIP_W;
      const label = isPos ? '6' : '\u22126';
      const railY = isPos ? RAIL_POS_Y : RAIL_NEG_Y;
      const items = [];
      for (let i = 0; i < runs.length; i++) {
        const r = runs[i];
        const g = mk('g', { transform: 'translate(' + centers[i].toFixed(1) + ' ' + TRAY_CY + ')', opacity: '0' }, trayTagsG);
        const rect = mk('rect', {
          x: (-w / 2).toFixed(1),
          y: (-CHIP_H / 2).toFixed(1),
          width: w,
          height: CHIP_H,
          rx: '7',
          fill: 'var(--sk-pale)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '3',
        }, g);
        const txt = mk('text', {
          x: '0',
          y: '14',
          'text-anchor': 'middle',
          'font-family': 'inherit',
          'font-size': '42.3',
          'font-weight': '650',
          fill: 'var(--sk-navy)',
        }, g);
        txt.textContent = label;
        items.push({
          g: { el: g, cache: { opacity: '0', transform: 'translate(' + centers[i].toFixed(1) + ' ' + TRAY_CY + ')' } },
          rect: { el: rect, cache: { fill: 'var(--sk-pale)', stroke: 'var(--sk-navy)', 'stroke-width': '3' } },
          hitX: xOf(r.sampleIdx),
          slotX: centers[i],
          railY,
          sampleIdx: r.sampleIdx,
          hitTime: tagHitTime(r, bounds),
        });
      }
      return items;
    };

    const posChips = buildChips(posTagRuns, posCenters, posBounds, true);
    const negChips = buildChips(negTagRuns, negCenters, negBounds, false);

    this._state = {
      svg,
      injected: [overlaysG, dotsG, trayTagsG],
      clearedGroups: [xTicksG, rulerTicksTopG, rulerTicksBotG, flatTopsG],
      traceEl,
      sweepVeil: wrap(sweepVeilEl),
      dropGuide: wrap(dropGuideEl),
      caliper: wrap(caliperEl),
      cursorLine: wrap(cursorLineEl),
      topJaw: wrap(topJawEl),
      botJaw: wrap(botJawEl),
      wheel: wrap(wheelEl),
      caliperVal: wrap(caliperValEl),
      hitRing: wrap(hitRingEl),
      clipboard: wrap(clipboardEl),
      badgePosRect: wrap(badgePosG ? badgePosG.querySelector('rect') : null),
      badgeNegRect: wrap(badgeNegG ? badgeNegG.querySelector('rect') : null),
      posOverlay: wrap(posOverlayEl),
      negOverlay: wrap(negOverlayEl),
      divider: dividerEl,
      hasData,
      data,
      nSamples,
      posBars,
      negBars,
      posDots,
      negDots,
      posChips,
      negChips,
      posBounds,
      negBounds,
      posRuns: sweepPosRuns,
      negRuns: sweepNegRuns,
      allPosRuns,
      allNegRuns,
      posTagRuns,
      negTagRuns,
      // Dynamic state
      step: 0,
      prevStep: 0,
      transitionFromX: null,
      lastCaliperX: CALIPER_REST_X,
      // Constants needed in draw
      PLOT_LEFT,
      X_STEP,
      RAIL_POS,
      RAIL_NEG,
      RAIL_POS_Y,
      RAIL_NEG_Y,
      RAIL_EPS,
      TRAY_CY,
      CALIPER_REST_X,
      WHEEL_RADIUS,
      SWEEP_DUR,
      DROP_DUR,
      HOLD_END,
      REWIND_DUR,
      CYCLE_DUR,
      SWEEP_TAIL,
      STEP_TRANS_DUR,
      RAIL_FADE_DUR,
      GUIDE_DUR,
      RING_DUR,
      DOT_POP_DUR,
      xOf,
      clamp01,
      smoothEnd,
    };

    // Draw initial visible frame right away so data appear immediately at slide open
    this.draw(api, 0, 0);
  },

  step(n, api) {
    const s = this._state;
    if (!s) return;
    const target = Math.max(0, Math.min(2, Number(n) || 0));
    if (target !== s.step) {
      // Smoothly glide from previous caliper X only when moving between active steps
      if (s.step >= 1 && target >= 1) {
        s.transitionFromX = s.lastCaliperX;
      } else {
        s.transitionFromX = null;
      }
      s.prevStep = s.step;
      s.step = target;
    }
    if (api && typeof api.t === 'number') {
      this.draw(api, api.t, 0);
    }
  },

  draw(api, t) {
    const s = this._state;
    if (!s) return;

    const time = Number.isFinite(t) ? t : 0;
    const stepStarted = api && Number.isFinite(api.stepStarted) ? api.stepStarted : 0;
    const elapsed = Math.max(0, time - stepStarted);
    const step = s.step;

    const setCached = (item, attr, val) => {
      if (!item) return;
      const str = String(val);
      if (item.cache[attr] !== str) {
        item.cache[attr] = str;
        item.el.setAttribute(attr, str);
      }
    };

    const setText = (item, txt) => {
      if (!item) return;
      if (item.text !== txt) {
        item.text = txt;
        item.el.textContent = txt;
      }
    };

    const easeInOutCubic = (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
    const easeOutQuad = (p) => 1 - (1 - p) * (1 - p);

    // Subtle organic breathing on the inspector's clipboard arm at its own independent rhythm
    if (s.clipboard) {
      const breathDeg = Math.sin(time * ((Math.PI * 2) / 4.7)) * 0.9;
      setCached(s.clipboard, 'transform', 'rotate(' + breathDeg.toFixed(2) + ' 1754 362)');
    }

    // Rail overlay fade blend (smoothly moves orange edge highlight across step changes)
    const fadeP = s.clamp01(elapsed / s.RAIL_FADE_DUR);
    const posTargetOp = step === 1 ? 1 : 0;
    const negTargetOp = step === 2 ? 1 : 0;
    const posStartOp = s.prevStep === 1 ? 1 : 0;
    const negStartOp = s.prevStep === 2 ? 1 : 0;
    const posOp = s.prevStep === step ? posTargetOp : posStartOp + (posTargetOp - posStartOp) * fadeP;
    const negOp = s.prevStep === step ? negTargetOp : negStartOp + (negTargetOp - negStartOp) * fadeP;
    setCached(s.posOverlay, 'opacity', posOp.toFixed(3));
    setCached(s.negOverlay, 'opacity', negOp.toFixed(3));

    // Active badge and jaw pointers
    if (step === 1) {
      setCached(s.topJaw, 'fill', 'var(--sk-accent)');
      setCached(s.botJaw, 'fill', 'var(--sk-pale-strong)');
      setCached(s.badgePosRect, 'fill', 'var(--sk-accent-soft)');
      setCached(s.badgePosRect, 'stroke', 'var(--sk-accent)');
      setCached(s.badgePosRect, 'stroke-width', '3.5');
      setCached(s.badgeNegRect, 'fill', 'var(--sk-card)');
      setCached(s.badgeNegRect, 'stroke', 'var(--sk-pale-border)');
      setCached(s.badgeNegRect, 'stroke-width', '2.5');
      setCached(s.cursorLine, 'stroke', 'var(--sk-accent)');
      setCached(s.divider, 'opacity', '0');
    } else if (step === 2) {
      setCached(s.topJaw, 'fill', 'var(--sk-pale-strong)');
      setCached(s.botJaw, 'fill', 'var(--sk-accent)');
      setCached(s.badgePosRect, 'fill', 'var(--sk-card)');
      setCached(s.badgePosRect, 'stroke', 'var(--sk-pale-border)');
      setCached(s.badgePosRect, 'stroke-width', '2.5');
      setCached(s.badgeNegRect, 'fill', 'var(--sk-accent-soft)');
      setCached(s.badgeNegRect, 'stroke', 'var(--sk-accent)');
      setCached(s.badgeNegRect, 'stroke-width', '3.5');
      setCached(s.cursorLine, 'stroke', 'var(--sk-accent)');
      setCached(s.divider, 'opacity', '0.75');
    } else {
      setCached(s.topJaw, 'fill', 'var(--sk-pale-strong)');
      setCached(s.botJaw, 'fill', 'var(--sk-pale-strong)');
      setCached(s.badgePosRect, 'fill', 'var(--sk-card)');
      setCached(s.badgePosRect, 'stroke', 'var(--sk-pale-border)');
      setCached(s.badgePosRect, 'stroke-width', '2.5');
      setCached(s.badgeNegRect, 'fill', 'var(--sk-card)');
      setCached(s.badgeNegRect, 'stroke', 'var(--sk-pale-border)');
      setCached(s.badgeNegRect, 'stroke-width', '2.5');
      setCached(s.cursorLine, 'stroke', 'var(--sk-blue-line)');
      setCached(s.divider, 'opacity', '0');
    }

    // Step 0 (resting state before arrow key)
    if (step === 0 || !s.hasData) {
      const restX = s.CALIPER_REST_X;
      s.lastCaliperX = restX;
      setCached(s.caliper, 'transform', 'translate(' + restX.toFixed(1) + ' 0)');
      const wheelDeg = ((restX - s.PLOT_LEFT) / s.WHEEL_RADIUS) * (180 / Math.PI);
      setCached(s.wheel, 'transform', 'translate(21 271) rotate(' + wheelDeg.toFixed(1) + ')');
      setCached(s.sweepVeil, 'width', '0');
      const curOp = 0.52 + 0.22 * Math.sin(time * 2.1);
      setCached(s.cursorLine, 'opacity', curOp.toFixed(3));
      setCached(s.dropGuide, 'opacity', '0');
      setCached(s.hitRing, 'opacity', '0');
      setText(s.caliperVal, '\u2013');

      for (let i = 0; i < s.posBars.length; i++) setCached(s.posBars[i], 'fill', 'var(--sk-blue-line)');
      for (let i = 0; i < s.negBars.length; i++) setCached(s.negBars[i], 'fill', 'var(--sk-blue-line)');
      for (let i = 0; i < s.posDots.length; i++) {
        setCached(s.posDots[i], 'r', '0');
        setCached(s.posDots[i], 'opacity', '0');
      }
      for (let i = 0; i < s.negDots.length; i++) {
        setCached(s.negDots[i], 'r', '0');
        setCached(s.negDots[i], 'opacity', '0');
      }
      for (let i = 0; i < s.posChips.length; i++) setCached(s.posChips[i].g, 'opacity', '0');
      for (let i = 0; i < s.negChips.length; i++) setCached(s.negChips[i].g, 'opacity', '0');
      return;
    }

    // Active step timing inside continuous 9.6 s cycle
    const tCyc = elapsed % s.CYCLE_DUR;
    const isPosActive = step === 1;
    const bounds = isPosActive ? s.posBounds : s.negBounds;
    const activeBars = isPosActive ? s.posBars : s.negBars;
    const passiveBars = isPosActive ? s.negBars : s.posBars;
    const activeDots = isPosActive ? s.posDots : s.negDots;
    const passiveDots = isPosActive ? s.negDots : s.posDots;
    const activeChips = isPosActive ? s.posChips : s.negChips;
    const passiveChips = isPosActive ? s.negChips : s.posChips;
    const targetRailVal = isPosActive ? s.RAIL_POS : s.RAIL_NEG;
    const activeRailY = isPosActive ? s.RAIL_POS_Y : s.RAIL_NEG_Y;
    const activeLabel = isPosActive ? '6' : '\u22126';

    const inSweep = tCyc < s.SWEEP_DUR;
    const inHold = tCyc >= s.SWEEP_DUR && tCyc < s.HOLD_END;
    const inRewind = tCyc >= s.HOLD_END;

    const startX = s.xOf(bounds.start);
    const endX = s.xOf(bounds.end);
    let targetIdx;
    let targetX;
    let rewindFade = 1;

    if (inSweep) {
      const frac = s.smoothEnd(tCyc / s.SWEEP_DUR, s.SWEEP_TAIL);
      targetIdx = bounds.start + (bounds.end - bounds.start) * frac;
      targetX = s.xOf(targetIdx);
    } else if (inHold) {
      targetIdx = bounds.end;
      targetX = endX;
    } else {
      const rP = s.clamp01((tCyc - s.HOLD_END) / s.REWIND_DUR);
      const rEase = easeInOutCubic(rP);
      targetIdx = bounds.end + (bounds.start - bounds.end) * rEase;
      targetX = s.xOf(targetIdx);
      rewindFade = s.clamp01(1 - rP / 0.5);
    }

    // Smooth blend when stepping between Step 1 and Step 2 (no snap/jump)
    let caliperX = targetX;
    if (s.transitionFromX !== null && elapsed < s.STEP_TRANS_DUR) {
      const tp = easeInOutCubic(s.clamp01(elapsed / s.STEP_TRANS_DUR));
      caliperX = s.transitionFromX + (targetX - s.transitionFromX) * tp;
    }
    s.lastCaliperX = caliperX;

    // Position caliper, roll thumb wheel physically without slipping, trail sweep veil
    setCached(s.caliper, 'transform', 'translate(' + caliperX.toFixed(1) + ' 0)');
    const wheelDeg = ((caliperX - s.PLOT_LEFT) / s.WHEEL_RADIUS) * (180 / Math.PI);
    setCached(s.wheel, 'transform', 'translate(21 271) rotate(' + wheelDeg.toFixed(1) + ')');
    setCached(s.sweepVeil, 'width', Math.max(0, caliperX - s.PLOT_LEFT).toFixed(1));

    // Independent gentle breathing on active cursor line
    const cursorOp = 0.78 + 0.22 * (0.5 + 0.5 * Math.sin(time * 2.9));
    setCached(s.cursorLine, 'opacity', cursorOp.toFixed(3));

    // Determine most recently launched tag chip on active rail
    let latestChip = null;
    let latestAge = Infinity;
    let allChipsLanded = activeChips.length > 0;
    for (let i = 0; i < activeChips.length; i++) {
      const c = activeChips[i];
      if (!inRewind && tCyc >= c.hitTime) {
        const age = tCyc - c.hitTime;
        if (age < latestAge) {
          latestAge = age;
          latestChip = c;
        }
        if (age < s.DROP_DUR) allChipsLanded = false;
      } else {
        allChipsLanded = false;
      }
    }

    // Update active step's flat-top bars (light up orange as cursor sweeps past them)
    for (let i = 0; i < activeBars.length; i++) {
      const b = activeBars[i];
      const passed = !inRewind && targetIdx >= b.start - 0.5;
      if (inRewind) {
        setCached(b, 'fill', rewindFade > 0.35 ? 'var(--sk-blue-band)' : 'var(--sk-pale-border)');
      } else if (passed) {
        setCached(b, 'fill', 'var(--sk-accent)');
      } else {
        setCached(b, 'fill', 'var(--sk-pale-border)');
      }
    }

    // Update passive step's flat-top bars (Step 2 keeps Step 1's +6 bars calm blue-band)
    for (let i = 0; i < passiveBars.length; i++) {
      setCached(passiveBars[i], 'fill', step === 2 ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)');
    }

    // Update active rail contact dots (leave dots aligned at exact rail height y = 302 or 434)
    let latestDot = null;
    let latestDotIdx = -1;
    for (let i = 0; i < activeDots.length; i++) {
      const d = activeDots[i];
      if (!inRewind && targetIdx >= d.sampleIdx) {
        latestDot = d;
        latestDotIdx = i;
      }
    }
    for (let i = 0; i < activeDots.length; i++) {
      const d = activeDots[i];
      if (inRewind) {
        const r = d.targetR * rewindFade;
        setCached(d, 'r', r.toFixed(2));
        setCached(d, 'opacity', rewindFade.toFixed(3));
        setCached(d, 'fill', 'var(--sk-blue-mid)');
      } else if (targetIdx >= d.sampleIdx) {
        const span = Math.max(1, bounds.end - bounds.start);
        const approxDist = targetIdx - d.sampleIdx;
        const popP = s.clamp01(approxDist / Math.max(1.2, span * (s.DOT_POP_DUR / s.SWEEP_DUR)));
        const r = inHold ? d.targetR : d.targetR * (0.4 + 0.6 * easeOutQuad(popP));
        setCached(d, 'r', r.toFixed(2));
        setCached(d, 'opacity', '1');
        setCached(d, 'fill', i === latestDotIdx ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      } else {
        setCached(d, 'r', '0');
        setCached(d, 'opacity', '0');
      }
    }

    // Update passive rail contact dots (Step 2 shows Step 1's +6 line calmly for comparison)
    for (let i = 0; i < passiveDots.length; i++) {
      const d = passiveDots[i];
      if (step === 2) {
        setCached(d, 'r', (d.isTag ? 5 : 3.5).toFixed(1));
        setCached(d, 'opacity', '0.75');
        setCached(d, 'fill', 'var(--sk-pale-strong)');
      } else {
        setCached(d, 'r', '0');
        setCached(d, 'opacity', '0');
      }
    }

    // Update active step's falling/seated tray tags
    for (let i = 0; i < activeChips.length; i++) {
      const c = activeChips[i];
      if (inRewind) {
        setCached(c.g, 'opacity', rewindFade.toFixed(3));
        setCached(c.g, 'transform', 'translate(' + c.slotX.toFixed(1) + ' ' + s.TRAY_CY + ')');
        setCached(c.rect, 'fill', 'var(--sk-card)');
        setCached(c.rect, 'stroke', 'var(--sk-navy)');
        setCached(c.rect, 'stroke-width', '3');
      } else if (tCyc < c.hitTime) {
        setCached(c.g, 'opacity', '0');
      } else {
        const age = tCyc - c.hitTime;
        const isLatest = c === latestChip;
        if (age < s.DROP_DUR) {
          const p = age / s.DROP_DUR;
          const px = easeInOutCubic(p);
          const py = p < 0.7 ? (p / 0.7) * (p / 0.7) * 0.88 : 0.88 + 0.12 * easeOutQuad((p - 0.7) / 0.3);
          const tx = c.hitX + (c.slotX - c.hitX) * px;
          const ty = c.railY + (s.TRAY_CY - c.railY) * py;
          const sc = p < 0.22 ? 1 + 0.08 * Math.sin((p / 0.22) * Math.PI) : 1;
          const op = s.clamp01(p / 0.08);
          setCached(
            c.g,
            'transform',
            'translate(' + tx.toFixed(1) + ' ' + ty.toFixed(1) + ')' + (sc > 1.005 ? ' scale(' + sc.toFixed(3) + ')' : '')
          );
          setCached(c.g, 'opacity', op.toFixed(3));
          setCached(c.rect, 'fill', 'var(--sk-accent-soft)');
          setCached(c.rect, 'stroke', 'var(--sk-accent)');
          setCached(c.rect, 'stroke-width', '3.5');
        } else {
          setCached(c.g, 'transform', 'translate(' + c.slotX.toFixed(1) + ' ' + s.TRAY_CY + ')');
          setCached(c.g, 'opacity', '1');
          if (isLatest && !(inHold && allChipsLanded && step === 2)) {
            setCached(c.rect, 'fill', 'var(--sk-accent-soft)');
            setCached(c.rect, 'stroke', 'var(--sk-accent)');
            setCached(c.rect, 'stroke-width', '3.5');
          } else if (isLatest && inHold) {
            setCached(c.rect, 'fill', 'var(--sk-accent-soft)');
            setCached(c.rect, 'stroke', 'var(--sk-accent)');
            setCached(c.rect, 'stroke-width', '3.5');
          } else {
            setCached(c.rect, 'fill', 'var(--sk-card)');
            setCached(c.rect, 'stroke', 'var(--sk-navy)');
            setCached(c.rect, 'stroke-width', '3');
          }
        }
      }
    }

    // Update passive step's tray tags (in Step 2, Step 1's '6' chips rest cleanly on the left)
    for (let i = 0; i < passiveChips.length; i++) {
      const c = passiveChips[i];
      if (step === 2) {
        setCached(c.g, 'transform', 'translate(' + c.slotX.toFixed(1) + ' ' + s.TRAY_CY + ')');
        setCached(c.g, 'opacity', '1');
        setCached(c.rect, 'fill', 'var(--sk-pale)');
        setCached(c.rect, 'stroke', 'var(--sk-blue-line)');
        setCached(c.rect, 'stroke-width', '2.5');
      } else {
        setCached(c.g, 'opacity', '0');
      }
    }

    // Vertical drop guide anchored cleanly to the launching rail hit
    if (latestChip && !inRewind && latestAge <= s.GUIDE_DUR) {
      const gx = latestChip.hitX.toFixed(1);
      setCached(s.dropGuide, 'x1', gx);
      setCached(s.dropGuide, 'x2', gx);
      setCached(s.dropGuide, 'y1', activeRailY);
      setCached(s.dropGuide, 'y2', '562');
      setCached(s.dropGuide, 'opacity', (0.9 * (1 - latestAge / s.GUIDE_DUR)).toFixed(3));
    } else {
      setCached(s.dropGuide, 'opacity', '0');
    }

    // Caliper digital readout head (exact rail value at the displayed sample, dash between hits)
    const endIdxClamped = Math.max(0, Math.min(s.nSamples - 1, Math.round(bounds.end)));
    const endOnRail = Math.abs(s.data[endIdxClamped] - targetRailVal) < s.RAIL_EPS;
    const displayedIdx = Math.round((caliperX - s.PLOT_LEFT) / s.X_STEP);
    const displayedSample = s.data[displayedIdx];
    const showRailVal = Math.abs(displayedSample - targetRailVal) < s.RAIL_EPS;
    setText(s.caliperVal, showRailVal ? activeLabel : '\u2013');

    // Active hit ring expanding from exact rail jaw point
    setCached(s.hitRing, 'cy', activeRailY);
    if (!inRewind && latestChip && latestAge <= s.RING_DUR) {
      const rp = latestAge / s.RING_DUR;
      setCached(s.hitRing, 'r', (7 + 16 * rp).toFixed(1));
      setCached(s.hitRing, 'opacity', (0.95 * (1 - rp)).toFixed(3));
    } else if (inHold && endOnRail) {
      const holdElapsed = tCyc - s.SWEEP_DUR;
      const tailFade = s.clamp01((s.HOLD_END - tCyc) / 0.35);
      const pulseP = (holdElapsed % 1.45) / 1.45;
      setCached(s.hitRing, 'r', (7 + 14 * pulseP).toFixed(1));
      setCached(s.hitRing, 'opacity', (0.72 * (1 - pulseP) * tailFade).toFixed(3));
    } else {
      setCached(s.hitRing, 'opacity', '0');
    }

    // Keep linter happy with unused reference tracking
    void latestDot;
  },

  dispose() {
    const s = this._state;
    if (!s) return;
    if (s.injected) {
      for (let i = 0; i < s.injected.length; i++) {
        const node = s.injected[i];
        if (node && node.parentNode) node.parentNode.removeChild(node);
      }
    }
    if (s.clearedGroups) {
      for (let i = 0; i < s.clearedGroups.length; i++) {
        if (s.clearedGroups[i]) s.clearedGroups[i].textContent = '';
      }
    }
    if (s.traceEl) s.traceEl.setAttribute('d', '');
    this._state = null;
  },
});
