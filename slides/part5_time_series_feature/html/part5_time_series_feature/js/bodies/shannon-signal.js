Scene.register('shannon-signal', {
  setup(api) {
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const root = api && api.slide ? api.slide : document;

    const q = (id) => root.querySelector('#shannon-signal-' + id);

    // Exact assigned teaching records (m/s^2) and bin edges (-2, 2, 4.5)
    const BEFORE = [-4, -3, -1, 0, 3, 4, 4.8, 4.9];
    const EDITED = [-4, 0, -1, 0, 0, 4, 0, 0];
    const MOVED = BEFORE.map((v, i) => v !== EDITED[i]);

    // Coordinate maps matching scene.svg.js exactly
    const Y_ZERO = 540;
    const Y_SCALE = 36; // px per m/s^2 (ticks: 4.5->378, 2->468, 0->540, -2->612, -5->720)
    const IDX_X0 = 232;
    const IDX_DX = 45; // 8 stems at 232..547 inside plot x=200..580
    const CABINET_X = 580;
    const DRAWER_CY = [674, 540, 423, 343]; // bin 0:<-2, bin 1:[-2,2), bin 2:[2,4.5), bin 3:>=4.5
    const SLOT_X0 = 617; // 42x42 tile centered at 617 (left edge 596)
    const SLOT_DX = 50; // 8 px gap; 6 tiles span 596..888 inside drawer 586..904
    const BAR_MAX_W = 364;
    const MAX_ENTROPY = Math.log(4) / Math.LN2; // 2 bit for 4 bins

    const valToY = (v) => Y_ZERO - v * Y_SCALE;
    const idxToX = (i) => IDX_X0 + i * IDX_DX;
    const slotToX = (s) => SLOT_X0 + s * SLOT_DX;
    const binIndex = (v) => (v < -2 ? 0 : v < 2 ? 1 : v < 4.5 ? 2 : 3);

    function computePlan(values) {
      const bins = new Array(values.length);
      const slots = new Array(values.length);
      const counts = [0, 0, 0, 0];
      for (let i = 0; i < values.length; i++) {
        const b = binIndex(values[i]);
        bins[i] = b;
        slots[i] = counts[b];
        counts[b]++;
      }
      return { values, bins, slots, counts };
    }

    function entropyBits(counts) {
      let total = 0;
      for (let i = 0; i < counts.length; i++) total += counts[i];
      if (total === 0) return null;
      let h = 0;
      for (let i = 0; i < counts.length; i++) {
        if (counts[i] > 0) {
          const p = counts[i] / total;
          h -= p * (Math.log(p) / Math.LN2);
        }
      }
      return h;
    }

    function formatEntropy(h) {
      if (h === null || !Number.isFinite(h)) return '–';
      return h.toFixed(2);
    }

    const beforePlan = computePlan(BEFORE);
    const editedPlan = computePlan(EDITED);
    const beforeH = entropyBits(beforePlan.counts);
    const editedH = entropyBits(editedPlan.counts);
    const beforeBarW = (beforeH / MAX_ENTROPY) * BAR_MAX_W;
    const editedBarW = (editedH / MAX_ENTROPY) * BAR_MAX_W;

    const clamp01 = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x);
    const lerp = (a, b, k) => a + (b - a) * k;
    const easeOutCubic = (k) => 1 - Math.pow(1 - k, 3);
    const easeInOutCubic = (k) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
    const easeOutBack = (k) => {
      const c1 = 1.70158;
      const c3 = c1 + 1;
      return 1 + c3 * Math.pow(k - 1, 3) + c1 * Math.pow(k - 1, 2);
    };

    // Exact path lengths along #shannon-signal-bracket:
    // (1006,343) -> (1024,343) -> (1024,796) -> arc(r=10, center 1014,796) -> (988,806)
    const BR_SEG1 = 18;
    const BR_SEG2 = 453;
    const BR_ARC = 5 * Math.PI;
    const BR_SEG4 = 26;
    const BR_TOTAL = BR_SEG1 + BR_SEG2 + BR_ARC + BR_SEG4;

    function bracketPoint(p) {
      let d = clamp01(p) * BR_TOTAL;
      if (d <= BR_SEG1) return [1006 + d, 343];
      d -= BR_SEG1;
      if (d <= BR_SEG2) return [1024, 343 + d];
      d -= BR_SEG2;
      if (d <= BR_ARC) {
        const ang = (d / BR_ARC) * (Math.PI / 2);
        return [1014 + 10 * Math.cos(ang), 796 + 10 * Math.sin(ang)];
      }
      d -= BR_ARC;
      return [1014 - d, 806];
    }

    // Grab static SVG elements
    const zeroBandHl = q('zero-band-hl');
    const scanner = q('scanner');
    const ghostsG = q('ghosts');
    const stemsG = q('stems');
    const tilesG = q('tiles');
    const flyersG = q('flyers');
    const bracketPulse = q('bracket-pulse');
    const entropyBar = q('entropy-bar');
    const entropyVal = q('entropy-val');

    const drawerHl = [q('drawer-hl-0'), q('drawer-hl-1'), q('drawer-hl-2'), q('drawer-hl-3')];
    const countEls = [q('count-0'), q('count-1'), q('count-2'), q('count-3')];

    // Attribute & text cache to keep DOM writes minimal per frame
    const attrCache = new WeakMap();
    function setAttr(el, name, val) {
      if (!el) return;
      let map = attrCache.get(el);
      if (!map) {
        map = Object.create(null);
        attrCache.set(el, map);
      }
      const s = typeof val === 'number' ? String(Math.round(val * 100) / 100) : String(val);
      if (map[name] !== s) {
        map[name] = s;
        el.setAttribute(name, s);
      }
    }
    function setText(el, txt) {
      if (!el) return;
      const s = String(txt);
      if (el.textContent !== s) el.textContent = s;
    }

    function clearGroup(g) {
      if (!g) return;
      while (g.firstChild) g.removeChild(g.firstChild);
    }

    function mk(tag, attrs, parent) {
      const node = document.createElementNS(SVG_NS, tag);
      if (attrs) {
        const keys = Object.keys(attrs);
        for (let i = 0; i < keys.length; i++) {
          node.setAttribute(keys[i], String(attrs[keys[i]]));
        }
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    clearGroup(ghostsG);
    clearGroup(stemsG);
    clearGroup(tilesG);
    clearGroup(flyersG);

    // 1. Build ghost markers & vertical shift arrows for the 4 moved samples
    const ghostItems = [];
    for (let i = 0; i < BEFORE.length; i++) {
      if (!MOVED[i]) continue;
      const x = idxToX(i);
      const yFrom = valToY(BEFORE[i]);
      const yTo = valToY(EDITED[i]);
      const dir = yTo > yFrom ? 1 : -1;
      const lineStart = yFrom + dir * 9;
      const tipY = yTo - dir * 11;
      const baseY = tipY - dir * 9;
      const lineEnd = baseY;

      const g = mk('g', { opacity: '0' }, ghostsG);
      mk('line', {
        x1: x, y1: lineStart, x2: x, y2: lineEnd,
        stroke: 'var(--sk-accent)', 'stroke-width': '2.5',
        'stroke-dasharray': '5 5', 'stroke-linecap': 'round',
      }, g);
      mk('polygon', {
        points: `${x - 5.5},${baseY} ${x + 5.5},${baseY} ${x},${tipY}`,
        fill: 'var(--sk-accent)',
      }, g);
      mk('circle', {
        cx: x, cy: yFrom, r: '8',
        fill: 'var(--sk-card)', stroke: 'var(--sk-accent)',
        'stroke-width': '2.5', 'stroke-dasharray': '4 3',
      }, g);
      ghostItems.push({ index: i, el: g });
    }

    // 2. Build 8 stems and sample heads
    const stemItems = [];
    for (let i = 0; i < BEFORE.length; i++) {
      const x = idxToX(i);
      const y0 = valToY(BEFORE[i]);
      const g = mk('g', {}, stemsG);
      const line = mk('line', {
        x1: x, y1: Y_ZERO, x2: x, y2: y0,
        stroke: 'var(--sk-blue-mid)', 'stroke-width': '4.5', 'stroke-linecap': 'round',
      }, g);
      const headG = mk('g', { transform: `translate(${x} ${y0})` }, g);
      const pulse = mk('circle', {
        cx: '0', cy: '0', r: '14',
        fill: 'none', stroke: 'var(--sk-accent)', 'stroke-width': '2.5', opacity: '0',
      }, headG);
      const head = mk('circle', {
        cx: '0', cy: '0', r: '10.5',
        fill: 'var(--sk-blue-mid)', stroke: 'var(--sk-navy)', 'stroke-width': '3.5',
      }, headG);
      mk('circle', { cx: '0', cy: '0', r: '3', fill: 'var(--sk-card)' }, headG);
      stemItems.push({ x, line, headG, pulse, head });
    }

    // 3. Build 8 drawer tiles (42x42 rounded tokens clipped inside cabinet)
    const tileItems = [];
    for (let i = 0; i < BEFORE.length; i++) {
      const g = mk('g', { opacity: '0', transform: 'translate(617 540)' }, tilesG);
      const outer = mk('rect', {
        x: '-21', y: '-21', width: '42', height: '42', rx: '7',
        fill: 'var(--sk-blue-mid)', stroke: 'var(--sk-navy)', 'stroke-width': '3',
        'stroke-linejoin': 'round',
      }, g);
      const inner = mk('rect', {
        x: '-12', y: '-12', width: '24', height: '24', rx: '3.5',
        fill: 'var(--sk-blue-band)',
      }, g);
      const dot = mk('circle', {
        cx: '0', cy: '0', r: '3.2',
        fill: 'var(--sk-card)',
      }, g);
      tileItems.push({ el: g, outer, inner, dot });
    }

    // 4. Build 8 flying sample tokens traveling horizontally into drawers
    const flyerItems = [];
    for (let i = 0; i < BEFORE.length; i++) {
      const g = mk('g', { opacity: '0', transform: 'translate(232 540)' }, flyersG);
      const wake = mk('line', {
        x1: '-26', y1: '0', x2: '-11', y2: '0',
        stroke: 'var(--sk-accent)', 'stroke-width': '3', 'stroke-linecap': 'round',
      }, g);
      const body = mk('circle', {
        cx: '0', cy: '0', r: '9',
        fill: 'var(--sk-accent)', stroke: 'var(--sk-navy)', 'stroke-width': '2.5',
      }, g);
      mk('circle', { cx: '0', cy: '0', r: '2.8', fill: 'var(--sk-card)' }, g);
      flyerItems.push({ el: g, wake, body });
    }

    // Helper: compute staggered stem-morph progress for the 4 moved samples
    function movedSlideAlpha(i, startT, stagger, dur, tLocal) {
      if (!MOVED[i]) return 0;
      const moveRank = i === 1 ? 0 : i === 4 ? 1 : i === 6 ? 2 : 3;
      return easeInOutCubic(clamp01((tLocal - (startT + moveRank * stagger)) / dur));
    }

    // Apply visual theme (blue = unchanged, orange = moved token) to a tile
    function styleTile(tile, isAccent) {
      if (isAccent) {
        setAttr(tile.outer, 'fill', 'var(--sk-accent)');
        setAttr(tile.inner, 'fill', 'var(--sk-accent-soft)');
        setAttr(tile.dot, 'fill', 'var(--sk-navy)');
      } else {
        setAttr(tile.outer, 'fill', 'var(--sk-blue-mid)');
        setAttr(tile.inner, 'fill', 'var(--sk-blue-band)');
        setAttr(tile.dot, 'fill', 'var(--sk-card)');
      }
    }

    // Shared renderer for a single snapshot state object
    function renderState(s, t) {
      setAttr(zeroBandHl, 'opacity', s.zeroBandHl);

      // Scanner
      setAttr(scanner, 'opacity', s.scannerAlpha);
      setAttr(scanner, 'transform', `translate(${s.scannerX} 0)`);

      // Ghosts
      for (let g = 0; g < ghostItems.length; g++) {
        const gi = ghostItems[g];
        setAttr(gi.el, 'opacity', s.ghostAlphas[gi.index] || 0);
      }

      // Stems
      for (let i = 0; i < BEFORE.length; i++) {
        const st = stemItems[i];
        const y = valToY(s.heights[i]);
        setAttr(st.line, 'y2', y);
        setAttr(st.line, 'stroke', s.stemColors[i]);
        setAttr(st.head, 'fill', s.stemColors[i]);
        setAttr(st.headG, 'transform', `translate(${st.x} ${y})`);
        const pr = s.pulseOpacities[i];
        setAttr(st.pulse, 'opacity', pr);
        if (pr > 0.01) setAttr(st.pulse, 'r', s.pulseRadii[i]);
      }

      // Drawer highlights
      for (let b = 0; b < 4; b++) {
        setAttr(drawerHl[b], 'opacity', s.drawerHl[b]);
      }

      // Tiles
      for (let i = 0; i < BEFORE.length; i++) {
        const tile = tileItems[i];
        const td = s.tiles[i];
        setAttr(tile.el, 'opacity', td.opacity);
        if (td.opacity > 0.005) {
          styleTile(tile, td.accent);
          const bob = td.bob ? Math.sin(t * 2.3 + i * 0.92) * 1.6 * td.bob : 0;
          const sc = td.scale;
          if (Math.abs(sc - 1) > 0.003) {
            setAttr(tile.el, 'transform', `translate(${td.x} ${td.y + bob}) scale(${sc})`);
          } else {
            setAttr(tile.el, 'transform', `translate(${td.x} ${td.y + bob})`);
          }
        }
      }

      // Flyers
      for (let i = 0; i < BEFORE.length; i++) {
        const fl = flyerItems[i];
        const fd = s.flyers[i];
        setAttr(fl.el, 'opacity', fd.opacity);
        if (fd.opacity > 0.005) {
          setAttr(fl.el, 'transform', `translate(${fd.x} ${fd.y})`);
          const fc = fd.accent ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
          setAttr(fl.body, 'fill', fc);
          setAttr(fl.wake, 'stroke', fc);
          setAttr(fl.wake, 'opacity', fd.wakeAlpha);
        }
      }

      // Counts
      for (let b = 0; b < 4; b++) {
        setText(countEls[b], s.countTexts[b]);
        setAttr(countEls[b], 'opacity', s.countAlphas[b]);
        setAttr(countEls[b], 'fill', s.countColors[b]);
        setAttr(countEls[b], 'transform', s.countOffsets[b] ? `translate(0 ${s.countOffsets[b]})` : 'translate(0 0)');
      }

      // Bracket pulse
      setAttr(bracketPulse, 'opacity', s.pulseAlpha);
      if (s.pulseAlpha > 0.01) {
        setAttr(bracketPulse, 'cx', s.pulseX);
        setAttr(bracketPulse, 'cy', s.pulseY);
        setAttr(bracketPulse, 'r', s.pulseR);
      }

      // Entropy readout & mini bar
      setText(entropyVal, s.entropyText);
      setAttr(entropyVal, 'opacity', s.entropyAlpha);
      setAttr(entropyBar, 'width', Math.max(0, Math.min(BAR_MAX_W, s.barWidth)));
      setAttr(entropyBar, 'fill', s.barColor);
    }

    // Build a clean blank state template
    function emptyState() {
      const tiles = [];
      const flyers = [];
      for (let i = 0; i < BEFORE.length; i++) {
        tiles.push({ x: SLOT_X0, y: Y_ZERO, opacity: 0, scale: 1, accent: false, bob: 0 });
        flyers.push({ x: idxToX(i), y: Y_ZERO, opacity: 0, accent: true, wakeAlpha: 0 });
      }
      return {
        zeroBandHl: 0,
        scannerX: IDX_X0,
        scannerAlpha: 0,
        ghostAlphas: new Array(BEFORE.length).fill(0),
        heights: BEFORE.slice(),
        stemColors: new Array(BEFORE.length).fill('var(--sk-blue-mid)'),
        pulseOpacities: new Array(BEFORE.length).fill(0),
        pulseRadii: new Array(BEFORE.length).fill(14),
        drawerHl: [0, 0, 0, 0],
        tiles,
        flyers,
        countTexts: ['–', '–', '–', '–'],
        countAlphas: [0.55, 0.55, 0.55, 0.55],
        countColors: ['var(--sk-navy)', 'var(--sk-navy)', 'var(--sk-navy)', 'var(--sk-navy)'],
        countOffsets: [0, 0, 0, 0],
        pulseAlpha: 0,
        pulseX: 1006,
        pulseY: 343,
        pulseR: 7,
        entropyText: '–',
        entropyAlpha: 0.55,
        barWidth: 0,
        barColor: 'var(--sk-blue-mid)',
      };
    }

    // Deep-clone only the fields needed for smooth step-to-step crossfade
    function cloneSnapshot(s) {
      return {
        zeroBandHl: s.zeroBandHl,
        scannerX: s.scannerX,
        scannerAlpha: s.scannerAlpha,
        ghostAlphas: s.ghostAlphas.slice(),
        heights: s.heights.slice(),
        stemColors: s.stemColors.slice(),
        drawerHl: s.drawerHl.slice(),
        tiles: s.tiles.map((td) => ({ x: td.x, y: td.y, opacity: td.opacity, scale: td.scale, accent: td.accent, bob: 0 })),
        countTexts: s.countTexts.slice(),
        countAlphas: s.countAlphas.slice(),
        entropyText: s.entropyText,
        entropyAlpha: s.entropyAlpha,
        barWidth: s.barWidth,
        barColor: s.barColor,
      };
    }

    // Snapshot of the settled EDITED frame (used when looping Pass B -> Pass A seamlessly)
    function makeSettledEditedSnapshot() {
      const tiles = [];
      for (let i = 0; i < EDITED.length; i++) {
        tiles.push({
          x: slotToX(editedPlan.slots[i]),
          y: DRAWER_CY[editedPlan.bins[i]],
          opacity: 1,
          scale: 1,
          accent: MOVED[i],
          bob: 0,
        });
      }
      return {
        zeroBandHl: 0.42,
        scannerX: idxToX(7),
        scannerAlpha: 0.34,
        ghostAlphas: MOVED.map((m) => (m ? 1 : 0)),
        heights: EDITED.slice(),
        stemColors: MOVED.map((m) => (m ? 'var(--sk-accent)' : 'var(--sk-blue-mid)')),
        drawerHl: [0, 0.24, 0, 0],
        tiles,
        countTexts: editedPlan.counts.map(String),
        countAlphas: [1, 1, 1, 1],
        entropyText: formatEntropy(editedH),
        entropyAlpha: 1,
        barWidth: editedBarW,
        barColor: 'var(--sk-accent)',
      };
    }

    // Snapshot of the settled BEFORE frame (used during Pass A -> Pass B transition)
    function makeSettledBeforeSnapshot() {
      const tiles = [];
      for (let i = 0; i < BEFORE.length; i++) {
        tiles.push({
          x: slotToX(beforePlan.slots[i]),
          y: DRAWER_CY[beforePlan.bins[i]],
          opacity: 1,
          scale: 1,
          accent: false,
          bob: 0,
        });
      }
      return {
        zeroBandHl: 0,
        scannerX: idxToX(7),
        scannerAlpha: 0.34,
        ghostAlphas: new Array(BEFORE.length).fill(0),
        heights: BEFORE.slice(),
        stemColors: new Array(BEFORE.length).fill('var(--sk-blue-mid)'),
        drawerHl: [0, 0, 0, 0],
        tiles,
        countTexts: beforePlan.counts.map(String),
        countAlphas: [1, 1, 1, 1],
        entropyText: formatEntropy(beforeH),
        entropyAlpha: 1,
        barWidth: beforeBarW,
        barColor: 'var(--sk-blue-mid)',
      };
    }

    const settledEditedSnap = makeSettledEditedSnapshot();
    const settledBeforeSnap = makeSettledBeforeSnapshot();

    // Populate a replay sweep (shared by Steps 1, 2, and 3)
    // cfg: { plan, isEdited, beatStart, beatDt, flightDur, pulseStart, pulseDur, holdEnd, resetEnd, tLocal, globalT, prevSnap, morphStart, morphDur }
    function buildReplayState(cfg) {
      const s = emptyState();
      const {
        plan, isEdited, beatStart, beatDt, flightDur,
        pulseStart, pulseDur, holdEnd, resetEnd, tLocal, globalT,
        prevSnap, morphStart, morphDur,
      } = cfg;

      const vals = plan.values;
      const n = vals.length;
      const resetDur = Math.max(0.01, resetEnd - holdEnd);
      const inReset = tLocal >= holdEnd;
      const resetP = inReset ? clamp01((tLocal - holdEnd) / resetDur) : 0;
      const resetE = easeInOutCubic(resetP);

      // Fade-out duration for an incoming snapshot from prior step or prior sub-cycle
      const fadeDur = 0.42;
      const inFadeFromPrev = !!prevSnap && tLocal < fadeDur;
      const prevFadeK = inFadeFromPrev ? easeOutCubic(tLocal / fadeDur) : 1;

      // 1. Heights, ghosts, stem colors, and zero-bin highlight
      if (isEdited) {
        let baseZero = 0.42 + 0.06 * Math.sin(globalT * 2.0);
        if (tLocal < 0.9) baseZero *= easeOutCubic(clamp01((tLocal - 0.1) / 0.72));
        if (inReset) baseZero *= (1 - resetE);
        s.zeroBandHl = baseZero;

        let d1Base = 0.24 + 0.05 * Math.sin(globalT * 2.0 + 0.7);
        if (tLocal < 0.9) d1Base *= easeOutCubic(clamp01((tLocal - 0.15) / 0.72));
        if (inReset) d1Base *= (1 - resetE);
        s.drawerHl[1] = d1Base;

        for (let i = 0; i < n; i++) {
          if (MOVED[i]) {
            const slideIn = movedSlideAlpha(i, morphStart, 0.10, morphDur, tLocal);
            const slideOut = inReset ? resetE : 0;
            const k = slideIn * (1 - slideOut);
            s.heights[i] = lerp(BEFORE[i], EDITED[i], k);
            s.ghostAlphas[i] = clamp01(k * 1.15);
            s.stemColors[i] = k > 0.04 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
          } else {
            s.heights[i] = BEFORE[i];
            s.stemColors[i] = 'var(--sk-blue-mid)';
          }
        }
      } else {
        // BEFORE record: glide stems back smoothly if coming from EDITED snapshot
        const backK = prevSnap ? easeInOutCubic(clamp01(tLocal / 0.48)) : 1;
        s.zeroBandHl = prevSnap ? prevSnap.zeroBandHl * (1 - backK) : 0;
        s.drawerHl[1] = prevSnap ? prevSnap.drawerHl[1] * (1 - backK) : 0;
        for (let i = 0; i < n; i++) {
          const fromH = prevSnap ? prevSnap.heights[i] : BEFORE[i];
          s.heights[i] = lerp(fromH, BEFORE[i], backK);
          s.ghostAlphas[i] = prevSnap ? prevSnap.ghostAlphas[i] * (1 - backK) : 0;
          s.stemColors[i] = (prevSnap && MOVED[i] && backK < 0.5 && prevSnap.stemColors[i] === 'var(--sk-accent)')
            ? 'var(--sk-accent)'
            : 'var(--sk-blue-mid)';
        }
      }

      // 2. Scanner playhead position & opacity
      const lastLaunch = beatStart + (n - 1) * beatDt;
      if (inReset) {
        s.scannerX = lerp(idxToX(n - 1), idxToX(0), resetE);
        s.scannerAlpha = lerp(0.36, 0.18, resetE);
      } else if (tLocal < beatStart) {
        const startX = prevSnap ? prevSnap.scannerX : idxToX(0);
        const glideK = prevSnap ? easeInOutCubic(clamp01(tLocal / Math.max(0.2, beatStart))) : 1;
        s.scannerX = lerp(startX, idxToX(0), glideK);
        s.scannerAlpha = isEdited ? lerp(0.25, 0.85, clamp01(tLocal / Math.max(0.2, beatStart))) : lerp(0.45, 0.9, clamp01(tLocal / 0.25));
      } else if (tLocal <= lastLaunch + flightDur * 0.65) {
        const beatPos = (tLocal - beatStart) / beatDt;
        const idx = Math.min(n - 2, Math.max(0, Math.floor(beatPos)));
        const frac = clamp01(beatPos - idx);
        const snap = easeOutCubic(clamp01((frac - 0.74) / 0.26));
        s.scannerX = lerp(idxToX(idx), idxToX(idx + 1), snap);
        if (beatPos >= n - 1) s.scannerX = idxToX(n - 1);
        s.scannerAlpha = 1;
      } else {
        s.scannerX = idxToX(n - 1);
        s.scannerAlpha = 0.34 + 0.09 * Math.sin(globalT * 2.2);
      }

      // 3. Flying tokens, landed drawer tiles, running counts, arrival flashes
      const arrivedCounts = [0, 0, 0, 0];
      const lastArrival = [ -1, -1, -1, -1 ];
      let arrivedTotal = 0;

      for (let i = 0; i < n; i++) {
        const t0 = beatStart + i * beatDt;
        const tArr = t0 + flightDur;
        const b = plan.bins[i];
        const destX = slotToX(plan.slots[i]);
        const destY = DRAWER_CY[b];
        const startX = idxToX(i);
        const startY = valToY(vals[i]);

        // Active beat glow on the stem head
        if (tLocal >= t0 - 0.06 && tLocal < tArr + 0.16 && !inReset) {
          const ap = (tLocal - (t0 - 0.06)) / (flightDur + 0.22);
          s.pulseOpacities[i] = Math.sin(clamp01(ap) * Math.PI) * 0.92;
          s.pulseRadii[i] = 13 + 7 * easeOutCubic(clamp01(ap));
          if (!isEdited) s.stemColors[i] = 'var(--sk-accent)';
        }

        // Flying token in transit
        if (tLocal >= t0 && tLocal < tArr && !inReset) {
          const f = clamp01((tLocal - t0) / flightDur);
          const e = easeInOutCubic(f);
          const x = lerp(startX, destX, e);
          // Stay strictly horizontal across the plot; start easing into drawer center
          // right at the mouth (x > 556) so high values like 4.8 clear shelf y=373
          const bendStart = b === 3 ? 556 : CABINET_X;
          let y = startY;
          if (x > bendStart) {
            const insideK = clamp01((x - bendStart) / Math.max(1, destX - bendStart));
            y = lerp(startY, destY, easeInOutCubic(insideK));
          }
          const fl = s.flyers[i];
          fl.x = x;
          fl.y = y;
          fl.opacity = f > 0.9 ? (1 - f) / 0.1 : Math.min(1, f * 6);
          fl.accent = isEdited ? MOVED[i] : true;
          fl.wakeAlpha = f > 0.8 ? (1 - f) / 0.2 : 0.85;
        }

        // Landed tile in drawer
        if (tLocal >= tArr) {
          arrivedTotal++;
          arrivedCounts[b]++;
          if (tArr > lastArrival[b]) lastArrival[b] = tArr;

          const age = tLocal - tArr;
          const tile = s.tiles[i];
          tile.x = destX;
          tile.y = destY;
          tile.accent = isEdited ? MOVED[i] : false;
          tile.scale = age < 0.24 ? lerp(0.72, 1, easeOutBack(age / 0.24)) : 1;
          tile.bob = age > 0.24 ? clamp01((age - 0.24) / 0.4) * (1 - resetE) : 0;
          tile.opacity = inReset ? (1 - resetE) : clamp01(age / 0.08);
        }
      }

      // If still in the short crossfade out of the previous snapshot, display old fading tiles
      if (inFadeFromPrev && arrivedTotal === 0) {
        for (let i = 0; i < n; i++) {
          const ot = prevSnap.tiles[i];
          if (ot && ot.opacity > 0.01) {
            s.tiles[i].x = ot.x;
            s.tiles[i].y = ot.y;
            s.tiles[i].scale = ot.scale;
            s.tiles[i].accent = ot.accent;
            s.tiles[i].bob = 0;
            s.tiles[i].opacity = ot.opacity * (1 - prevFadeK);
          }
        }
      }

      // Drawer arrival highlights
      for (let b = 0; b < 4; b++) {
        if (lastArrival[b] >= 0 && !inReset) {
          const since = tLocal - lastArrival[b];
          if (since >= 0 && since < 0.48) {
            const flash = (1 - easeOutCubic(since / 0.48)) * (b === 1 && isEdited ? 0.48 : 0.55);
            s.drawerHl[b] = Math.max(s.drawerHl[b], s.drawerHl[b] + flash);
          }
        }
        s.drawerHl[b] = Math.min(0.78, s.drawerHl[b]);
      }

      // Counts beside each drawer
      if (inFadeFromPrev && arrivedTotal === 0) {
        for (let b = 0; b < 4; b++) {
          s.countTexts[b] = prevSnap.countTexts[b];
          s.countAlphas[b] = prevSnap.countAlphas[b] * (1 - prevFadeK);
        }
      } else if (arrivedTotal === 0) {
        for (let b = 0; b < 4; b++) {
          s.countTexts[b] = '–';
          s.countAlphas[b] = 0.5;
        }
      } else {
        for (let b = 0; b < 4; b++) {
          s.countTexts[b] = String(arrivedCounts[b]);
          s.countAlphas[b] = inReset ? Math.max(0, 1 - resetE * 1.25) : 1;
          if (lastArrival[b] >= 0 && !inReset) {
            const since = tLocal - lastArrival[b];
            if (since >= 0 && since < 0.30) {
              const k = 1 - easeOutCubic(since / 0.30);
              s.countColors[b] = k > 0.35 ? 'var(--sk-accent)' : 'var(--sk-navy)';
              s.countOffsets[b] = -4 * k;
            }
          }
        }
      }

      // 4. Trailing bracket pulse & completed-window entropy readout
      const finalH = entropyBits(plan.counts);
      const finalW = (finalH / MAX_ENTROPY) * BAR_MAX_W;
      const barCol = isEdited ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
      const entropyReadyAt = pulseStart + pulseDur * 0.92;

      if (tLocal >= pulseStart && tLocal < pulseStart + pulseDur && !inReset) {
        const bp = clamp01((tLocal - pulseStart) / pulseDur);
        const pt = bracketPoint(easeInOutCubic(bp));
        s.pulseX = pt[0];
        s.pulseY = pt[1];
        s.pulseAlpha = bp < 0.08 ? bp / 0.08 : bp > 0.92 ? (1 - bp) / 0.08 : 1;
        s.pulseR = 7;
      } else if (tLocal >= entropyReadyAt && !inReset) {
        // Gentle recurring pulse down the bracket while holding the finished frame
        const holdElapsed = tLocal - entropyReadyAt;
        const loopP = (holdElapsed % 1.85) / 1.05;
        if (loopP <= 1) {
          const pt = bracketPoint(easeInOutCubic(loopP));
          s.pulseX = pt[0];
          s.pulseY = pt[1];
          s.pulseAlpha = (loopP < 0.12 ? loopP / 0.12 : loopP > 0.88 ? (1 - loopP) / 0.12 : 1) * 0.72;
          s.pulseR = 5.5;
        }
      }

      if (inFadeFromPrev) {
        s.entropyText = prevSnap.entropyText;
        s.entropyAlpha = prevSnap.entropyAlpha * (1 - prevFadeK);
        s.barWidth = prevSnap.barWidth * (1 - prevFadeK);
        s.barColor = prevSnap.barColor;
      } else if (tLocal >= entropyReadyAt) {
        const growK = easeOutCubic(clamp01((tLocal - entropyReadyAt) / 0.30));
        s.entropyText = formatEntropy(finalH);
        s.entropyAlpha = inReset ? Math.max(0, 1 - resetE * 1.4) : 1;
        s.barWidth = inReset ? finalW * (1 - resetE) : finalW * growK;
        s.barColor = barCol;
      } else {
        s.entropyText = '–';
        s.entropyAlpha = 0.55;
        s.barWidth = 0;
        s.barColor = barCol;
      }

      return s;
    }

    // Scene state variables
    let currentStep = 1;
    let fallbackStepStart = 0;
    let lastDrawnState = null;
    let transitionFrom = null;
    let stepCycleSeen = 0;

    function applyStep(n) {
      const clamped = n <= 1 ? 1 : n === 2 ? 2 : 3;
      if (clamped !== currentStep && lastDrawnState) {
        transitionFrom = cloneSnapshot(lastDrawnState);
      }
      currentStep = clamped;
      stepCycleSeen++;
    }

    this._state = {
      q,
      zeroBandHl,
      scanner,
      ghostsG,
      stemsG,
      tilesG,
      flyersG,
      bracketPulse,
      entropyBar,
      entropyVal,
      render(api, t) {
        const stepStart = api && typeof api.stepStarted === 'number' ? api.stepStarted : fallbackStepStart;
        const elapsed = Math.max(0, t - stepStart);
        let state;

        if (currentStep === 1) {
          // Step 1: Equal-counts replay (8.6 s cycle, 3.28 s hold)
          const CYCLE = 8.6;
          const u = elapsed % CYCLE;
          const isFirstPass = elapsed < CYCLE;
          state = buildReplayState({
            plan: beforePlan,
            isEdited: false,
            beatStart: 0.10,
            beatDt: 0.52,
            flightDur: 0.50,
            pulseStart: 4.24,
            pulseDur: 0.62,
            holdEnd: 8.10,
            resetEnd: CYCLE,
            tLocal: u,
            globalT: t,
            prevSnap: isFirstPass ? transitionFrom : null,
            morphStart: 0,
            morphDur: 0.45,
          });
        } else if (currentStep === 2) {
          // Step 2: Slide 4 heights to 0 & replay edited frame (9.8 s cycle, 3.42 s hold)
          const CYCLE = 9.8;
          const u = elapsed % CYCLE;
          const isFirstPass = elapsed < CYCLE;
          state = buildReplayState({
            plan: editedPlan,
            isEdited: true,
            beatStart: 1.15,
            beatDt: 0.52,
            flightDur: 0.50,
            pulseStart: 5.29,
            pulseDur: 0.64,
            holdEnd: 9.30,
            resetEnd: CYCLE,
            tLocal: u,
            globalT: t,
            prevSnap: isFirstPass ? transitionFrom : null,
            morphStart: 0.10,
            morphDur: 0.58,
          });
        } else {
          // Step 3: Alternating Before (7.9 s, 3.20 s hold) & Edited (7.9 s, 2.83 s hold)
          const HALF = 7.9;
          const CYCLE = HALF * 2;
          const phase = elapsed % CYCLE;
          const isFirstCycle = elapsed < CYCLE;

          if (phase < HALF) {
            const prev = isFirstCycle && phase < HALF ? transitionFrom : settledEditedSnap;
            state = buildReplayState({
              plan: beforePlan,
              isEdited: false,
              beatStart: 0.48,
              beatDt: 0.46,
              flightDur: 0.42,
              pulseStart: 4.12,
              pulseDur: 0.58,
              holdEnd: HALF + 1, // crossfades cleanly into Pass B start instead of blanking
              resetEnd: HALF + 2,
              tLocal: phase,
              globalT: t,
              prevSnap: prev,
              morphStart: 0,
              morphDur: 0.45,
            });
          } else {
            const p = phase - HALF;
            state = buildReplayState({
              plan: editedPlan,
              isEdited: true,
              beatStart: 0.85,
              beatDt: 0.46,
              flightDur: 0.42,
              pulseStart: 4.49,
              pulseDur: 0.58,
              holdEnd: HALF + 1, // crossfades cleanly back into Pass A start instead of blanking
              resetEnd: HALF + 2,
              tLocal: p,
              globalT: t,
              prevSnap: settledBeforeSnap,
              morphStart: 0.05,
              morphDur: 0.52,
            });
          }
        }

        lastDrawnState = state;
        renderState(state, t);
      },
      setStep(n, api) {
        if (api && typeof api.stepStarted === 'number') {
          fallbackStepStart = api.stepStarted;
        }
        applyStep(n);
      },
      destroy() {
        clearGroup(ghostsG);
        clearGroup(stemsG);
        clearGroup(tilesG);
        clearGroup(flyersG);
        lastDrawnState = null;
        transitionFrom = null;
      },
    };

    // Draw initial visible frame immediately so data appear before t = 0.5 s
    this._state.render(api || { stepStarted: 0 }, 0);
  },

  step(n, api) {
    if (!this._state) return;
    this._state.setStep(n, api);
  },

  draw(api, t) {
    if (!this._state) return;
    this._state.render(api, t);
  },

  dispose() {
    if (!this._state) return;
    this._state.destroy();
    this._state = null;
  },
});
