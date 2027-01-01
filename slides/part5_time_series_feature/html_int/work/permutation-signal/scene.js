Scene.register('permutation-signal', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const $ = (id) => root.querySelector('#permutation-signal-' + id);

    function el(tag, attrs, parent) {
      const node = document.createElementNS(NS, tag);
      if (attrs) {
        for (const k in attrs) node.setAttribute(k, String(attrs[k]));
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    // Exact data from the slide statement
    const VALUES = [4, 7, 9, 10, 6, 11, 3];
    const ORDER = 3;

    // All 3! = 6 ordinal rank patterns in lexicographic order
    // Each triple [r0, r1, r2] gives the relative rank (0=low, 1=mid, 2=high) at each position
    const PATTERNS = [
      [0, 1, 2],
      [0, 2, 1],
      [1, 0, 2],
      [1, 2, 0],
      [2, 0, 1],
      [2, 1, 0],
    ];

    function tripleToRanks(a, b, c) {
      const arr = [
        { v: a, i: 0 },
        { v: b, i: 1 },
        { v: c, i: 2 },
      ];
      arr.sort((p, q) => (p.v !== q.v ? p.v - q.v : p.i - q.i));
      const ranks = [0, 0, 0];
      for (let r = 0; r < 3; r++) ranks[arr[r].i] = r;
      return ranks;
    }

    function patternIndex(ranks) {
      for (let p = 0; p < PATTERNS.length; p++) {
        if (
          PATTERNS[p][0] === ranks[0] &&
          PATTERNS[p][1] === ranks[1] &&
          PATTERNS[p][2] === ranks[2]
        ) {
          return p;
        }
      }
      return 0;
    }

    function calcEntropy(counts) {
      let total = 0;
      for (let i = 0; i < counts.length; i++) total += counts[i];
      if (total === 0) return 0;
      let h = 0;
      for (let i = 0; i < counts.length; i++) {
        if (counts[i] > 0) {
          const p = counts[i] / total;
          h -= p * Math.log2(p);
        }
      }
      return h;
    }

    // Calculate all five triples, their rank patterns, target channels, and cumulative counts/entropies
    const TRIPLES = [];
    const FINAL_COUNTS = [0, 0, 0, 0, 0, 0];
    const CUMULATIVE_COUNTS = [[0, 0, 0, 0, 0, 0]];
    const CUMULATIVE_H = [0];

    for (let i = 0; i <= VALUES.length - ORDER; i++) {
      const ranks = tripleToRanks(VALUES[i], VALUES[i + 1], VALUES[i + 2]);
      const ch = patternIndex(ranks);
      const slot = FINAL_COUNTS[ch];
      FINAL_COUNTS[ch] += 1;
      TRIPLES.push({ index: i, ranks, channel: ch, slot });
      const snap = FINAL_COUNTS.slice();
      CUMULATIVE_COUNTS.push(snap);
      CUMULATIVE_H.push(calcEntropy(snap));
    }

    const H_MAX = Math.log2(PATTERNS.length);
    const H_OBS = calcEntropy(FINAL_COUNTS);

    // Coordinate mapping functions (shared by axes, stems, stencil, and entropy gauge)
    const PLOT_Y0 = 410;
    const PLOT_Y12 = 254;
    const valToY = (v) => PLOT_Y0 - (v / 12) * (PLOT_Y0 - PLOT_Y12);
    const idxToX = (i) => 305 + i * 116;

    const CHAN_X = [213, 293, 373, 453, 533, 613];
    const TILE_SLOT_Y = [701, 653]; // bottom-up stack centers inside y=616..730

    const GAUGE_Y0 = 770;
    const GAUGE_YMAX = 624;
    const bitsToY = (h) => GAUGE_Y0 - (h / H_MAX) * (GAUGE_Y0 - GAUGE_YMAX);

    // Clear dynamic containers in case setup() is re-invoked
    const clearGroup = (g) => {
      while (g && g.firstChild) g.removeChild(g.firstChild);
    };

    const gYTicks = $('y-ticks');
    const gXTicks = $('x-ticks');
    const gStems = $('stems');
    const gStencilRanks = $('stencil-ranks');
    const gChuteGates = $('chute-gates');
    const gBadges = $('channel-badges');
    const gTiles = $('channel-tiles');
    const gCounts = $('channel-counts');
    const gFlowBeads = $('flow-beads');
    const gUniformMini = $('uniform-mini');

    [
      gYTicks,
      gXTicks,
      gStems,
      gStencilRanks,
      gChuteGates,
      gBadges,
      gTiles,
      gCounts,
      gFlowBeads,
      gUniformMini,
    ].forEach(clearGroup);

    // 1. Y-axis ticks (0, 6, 12)
    [0, 6, 12].forEach((v) => {
      const y = valToY(v);
      el(
        'line',
        {
          x1: 235,
          y1: y,
          x2: 245,
          y2: y,
          stroke: 'var(--sk-navy)',
          'stroke-width': 3.5,
          'stroke-linecap': 'round',
        },
        gYTicks
      );
      const t = el(
        'text',
        {
          x: 210,
          y: y + 15,
          'font-family': 'inherit',
          'font-size': 44,
          'font-weight': 650,
          fill: 'var(--sk-navy)',
          'text-anchor': 'end',
        },
        gYTicks
      );
      t.textContent = String(v);
    });

    // 2. X-axis ticks (1..7)
    for (let i = 0; i < VALUES.length; i++) {
      const x = idxToX(i);
      el(
        'line',
        {
          x1: x,
          y1: 424,
          x2: x,
          y2: 432,
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
          'stroke-linecap': 'round',
        },
        gXTicks
      );
      const t = el(
        'text',
        {
          x: x,
          y: 479,
          'font-family': 'inherit',
          'font-size': 44,
          'font-weight': 650,
          fill: 'var(--sk-navy)',
          'text-anchor': 'middle',
        },
        gXTicks
      );
      t.textContent = String(i + 1);
    }

    // 3. Stems for [4, 7, 9, 10, 6, 11, 3]
    const stemEls = [];
    for (let i = 0; i < VALUES.length; i++) {
      const x = idxToX(i);
      const yTop = valToY(VALUES[i]);
      const line = el(
        'line',
        {
          x1: x,
          y1: PLOT_Y0,
          x2: x,
          y2: yTop,
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 6,
          'stroke-linecap': 'round',
        },
        gStems
      );
      const dot = el(
        'circle',
        {
          cx: x,
          cy: yTop,
          r: 10,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3.5,
        },
        gStems
      );
      stemEls.push({ line, dot, x, yTop });
    }

    // 4. Stencil internal rank polyline & 3 highlight rings (local coords x = 305, 421, 537)
    const stencilPoly = el(
      'polyline',
      {
        points: '305,358 421,319 537,293',
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 4,
        'stroke-dasharray': '8 6',
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
      },
      gStencilRanks
    );
    const stencilRings = [305, 421, 537].map((cx) =>
      el(
        'circle',
        {
          cx,
          cy: PLOT_Y0,
          r: 15,
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': 3,
        },
        gStencilRanks
      )
    );

    // 5. Chute diverter gates (one above each of the 6 channels)
    const gateEls = CHAN_X.map((cx) => {
      const g = el('g', { transform: `translate(${cx - 14} 560)` }, gChuteGates);
      el(
        'line',
        {
          x1: 0,
          y1: 0,
          x2: 28,
          y2: 0,
          stroke: 'var(--sk-navy)',
          'stroke-width': 4,
          'stroke-linecap': 'round',
        },
        g
      );
      el(
        'circle',
        {
          cx: 0,
          cy: 0,
          r: 3.5,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
        },
        g
      );
      return { g, cx };
    });

    // Helper to draw a mini 3-dot rank motif inside a group
    function buildRankMotif(parent, ranks, dx, dy, dotR, dotFill) {
      const pts = ranks.map((r, i) => `${(i - 1) * dx},${(1 - r) * dy}`).join(' ');
      el(
        'polyline',
        {
          points: pts,
          fill: 'none',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.2,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        },
        parent
      );
      for (let i = 0; i < 3; i++) {
        el(
          'circle',
          {
            cx: (i - 1) * dx,
            cy: (1 - ranks[i]) * dy,
            r: dotR,
            fill: dotFill,
            stroke: 'var(--sk-navy)',
            'stroke-width': 1.8,
          },
          parent
        );
      }
    }

    // 6. Six channel header badges (y=596) and count readouts (y=792)
    const countEls = [];
    for (let c = 0; c < PATTERNS.length; c++) {
      const cx = CHAN_X[c];
      const badgeG = el('g', { transform: `translate(${cx} 596)` }, gBadges);
      buildRankMotif(badgeG, PATTERNS[c], 15, 8.5, 3.8, 'var(--sk-blue-mid)');

      const ct = el(
        'text',
        {
          x: cx,
          y: 792,
          'font-family': 'inherit',
          'font-size': 44,
          'font-weight': 650,
          fill: 'var(--sk-blue-line)',
          'text-anchor': 'middle',
        },
        gCounts
      );
      ct.textContent = '0';
      countEls.push(ct);
    }

    // 7. Stacked rank tiles for the 5 triples (one tile per triple, placed in its target channel & slot)
    const tileEls = TRIPLES.map((tr) => {
      const cx = CHAN_X[tr.channel];
      const cy = TILE_SLOT_Y[tr.slot];
      const g = el(
        'g',
        {
          transform: `translate(${cx} ${cy})`,
          opacity: 0,
        },
        gTiles
      );
      const rect = el(
        'rect',
        {
          x: -27,
          y: -20,
          width: 54,
          height: 40,
          rx: 7,
          fill: 'var(--sk-pale-strong)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 3,
          'stroke-linejoin': 'round',
        },
        g
      );
      buildRankMotif(g, tr.ranks, 15, 9, 4, 'var(--sk-blue-mid)');
      return { g, rect, cx, cy, triple: tr };
    });

    // 8. Flow conduit beads (x: 658..710, y: 718)
    const flowBeadEls = [];
    for (let b = 0; b < 5; b++) {
      const bead = el(
        'circle',
        {
          cx: 658,
          cy: 718,
          r: 5,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
          opacity: 0,
        },
        gFlowBeads
      );
      flowBeadEls.push(bead);
    }

    // 9. Uniform 6-channel mini rack (inside x=928..1082, y=786..838)
    const uniformMiniBars = [];
    for (let c = 0; c < 6; c++) {
      const x = 936 + c * 24;
      el(
        'rect',
        {
          x,
          y: 794,
          width: 18,
          height: 36,
          rx: 3,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 2,
        },
        gUniformMini
      );
      const bar = el(
        'rect',
        {
          x: x + 2,
          y: 828,
          width: 14,
          height: 0,
          rx: 2,
          fill: 'var(--sk-blue-mid)',
        },
        gUniformMini
      );
      uniformMiniBars.push(bar);
    }

    this._s = {
      step: 1,
      VALUES,
      TRIPLES,
      FINAL_COUNTS,
      CUMULATIVE_COUNTS,
      CUMULATIVE_H,
      H_MAX,
      H_OBS,
      PLOT_Y0,
      valToY,
      idxToX,
      CHAN_X,
      TILE_SLOT_Y,
      GAUGE_Y0,
      bitsToY,
      stemEls,
      stencilPoly,
      stencilRings,
      gateEls,
      countEls,
      tileEls,
      flowBeadEls,
      uniformMiniBars,
      rollerL: $('roller-left'),
      rollerR: $('roller-right'),
      stencil: $('stencil'),
      wheelL: $('stencil-wheel-l'),
      wheelR: $('stencil-wheel-r'),
      puck: $('travel-puck'),
      puckLine: $('puck-line'),
      puckDots: [$('puck-d0'), $('puck-d1'), $('puck-d2')],
      entropyFill: $('entropy-fill'),
      entropyMeniscus: $('entropy-meniscus'),
      entropyPointer: $('entropy-pointer'),
      entropyValue: $('entropy-value'),
      uniformGroup: $('uniform-group'),
      uniformFill: $('uniform-fill'),
      uniformMeniscus: $('uniform-meniscus'),
    };
  },

  step(n) {
    if (this._s) this._s.step = n;
  },

  draw(api, t) {
    const s = this._s;
    if (!s) return;

    const ease = (u) => {
      const c = Math.max(0, Math.min(1, u));
      return c * c * (3 - 2 * c);
    };
    const lerp = (a, b, u) => a + (b - a) * u;

    // Continuous mechanical roller rotation
    const rollerDeg = (t * 48) % 360;
    s.rollerL.setAttribute('transform', `translate(245 417) rotate(${rollerDeg.toFixed(1)})`);
    s.rollerR.setAttribute('transform', `translate(1055 417) rotate(${rollerDeg.toFixed(1)})`);

    // Initial stem emergence within first 0.35 s so data are visible immediately
    const openScale = ease(t / 0.35);

    const step = s.step;
    const tau = Math.max(0, t - (api.stepStarted || 0));

    // Helper: set stencil position, wheel rotation, and internal rank polyline
    const updateStencil = (dx, activeTripleIdx) => {
      s.stencil.setAttribute('transform', `translate(${dx.toFixed(1)} 0)`);
      const wheelDeg = ((dx / 7) * (180 / Math.PI)) % 360;
      s.wheelL.setAttribute('transform', `translate(305 246) rotate(${wheelDeg.toFixed(1)})`);
      s.wheelR.setAttribute('transform', `translate(537 246) rotate(${wheelDeg.toFixed(1)})`);

      const tr = s.TRIPLES[activeTripleIdx];
      const offset = tr.index * 116 - dx;
      s.stencilPoly.setAttribute('transform', `translate(${offset} 0)`);
      for (const ring of s.stencilRings) {
        ring.setAttribute('transform', `translate(${offset} 0)`);
      }
      const y0 = lerp(s.PLOT_Y0, s.valToY(s.VALUES[tr.index]), openScale);
      const y1 = lerp(s.PLOT_Y0, s.valToY(s.VALUES[tr.index + 1]), openScale);
      const y2 = lerp(s.PLOT_Y0, s.valToY(s.VALUES[tr.index + 2]), openScale);
      s.stencilPoly.setAttribute(
        'points',
        `305,${y0.toFixed(1)} 421,${y1.toFixed(1)} 537,${y2.toFixed(1)}`
      );
      s.stencilRings[0].setAttribute('cy', y0.toFixed(1));
      s.stencilRings[1].setAttribute('cy', y1.toFixed(1));
      s.stencilRings[2].setAttribute('cy', y2.toFixed(1));

      // Highlight the 3 stems inside the stencil in accent orange
      for (let i = 0; i < s.stemEls.length; i++) {
        const st = s.stemEls[i];
        const yTop = lerp(s.PLOT_Y0, st.yTop, openScale);
        st.line.setAttribute('y2', yTop.toFixed(1));
        st.dot.setAttribute('cy', yTop.toFixed(1));
        const inFrame = i >= tr.index && i <= tr.index + 2;
        st.line.setAttribute('stroke', inFrame ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        st.dot.setAttribute('fill', inFrame ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      }
    };

    // Helper: set puck rank motif
    const setPuckPattern = (ranks) => {
      const xs = [-16, 0, 16];
      const pts = [];
      for (let i = 0; i < 3; i++) {
        const y = (1 - ranks[i]) * 10;
        pts.push(`${xs[i]},${y}`);
        s.puckDots[i].setAttribute('cy', String(y));
      }
      s.puckLine.setAttribute('points', pts.join(' '));
    };

    // Helper: set entropy gauge visuals
    const setEntropyGauge = (hVal, showValue, rippleAmp) => {
      const ripple = showValue && hVal > 0 ? Math.sin(t * 2.6) * rippleAmp : 0;
      const fillY = Math.min(s.GAUGE_Y0, s.bitsToY(hVal) + ripple);
      const fillH = Math.max(0, s.GAUGE_Y0 - fillY);
      s.entropyFill.setAttribute('y', fillY.toFixed(1));
      s.entropyFill.setAttribute('height', fillH.toFixed(1));
      s.entropyMeniscus.setAttribute('y1', fillY.toFixed(1));
      s.entropyMeniscus.setAttribute('y2', fillY.toFixed(1));
      s.entropyMeniscus.setAttribute('opacity', fillH > 0.5 ? '1' : '0');

      if (showValue) {
        s.entropyPointer.setAttribute(
          'points',
          `766,${fillY.toFixed(1)} 780,${(fillY - 8).toFixed(1)} 780,${(fillY + 8).toFixed(1)}`
        );
        s.entropyPointer.setAttribute('opacity', '1');
        s.entropyValue.textContent = hVal.toFixed(2);
      } else {
        s.entropyPointer.setAttribute('opacity', '0');
        s.entropyValue.textContent = '–';
      }
    };

    // Helper: set uniform 6-channel comparison visuals
    const setUniformGauge = (groupOpacity, fillFrac) => {
      s.uniformGroup.setAttribute('opacity', groupOpacity.toFixed(2));
      const f = Math.max(0, Math.min(1, fillFrac));
      const ripple = 0;
      const uY = s.bitsToY(s.H_MAX * f) + ripple;
      const uH = Math.max(0, s.GAUGE_Y0 - uY);
      s.uniformFill.setAttribute('y', uY.toFixed(1));
      s.uniformFill.setAttribute('height', uH.toFixed(1));
      s.uniformMeniscus.setAttribute('y1', uY.toFixed(1));
      s.uniformMeniscus.setAttribute('y2', uY.toFixed(1));
      s.uniformMeniscus.setAttribute('opacity', uH > 0.5 ? '1' : '0');

      const miniH = 26 * f;
      const miniY = 828 - miniH;
      for (let c = 0; c < s.uniformMiniBars.length; c++) {
        s.uniformMiniBars[c].setAttribute('y', miniY.toFixed(1));
        s.uniformMiniBars[c].setAttribute('height', miniH.toFixed(1));
      }
    };

    // Helper: flow conduit beads
    const setFlowBeads = (active, speed) => {
      for (let b = 0; b < s.flowBeadEls.length; b++) {
        const bead = s.flowBeadEls[b];
        if (!active) {
          bead.setAttribute('opacity', '0');
        } else {
          const phase = (t * speed + b / s.flowBeadEls.length) % 1;
          const bx = 656 + phase * 56;
          const op = Math.sin(phase * Math.PI);
          bead.setAttribute('cx', bx.toFixed(1));
          bead.setAttribute('opacity', op.toFixed(2));
        }
      }
    };

    // =========================================================================
    // STEP 1 & STEP 3: Cyclic 5-triple sorting machine (9.0 s cycle, 2.9 s hold)
    // =========================================================================
    if (step === 1 || step === 3) {
      const CYCLE = 9.0;
      const SLOT_DUR = 1.1; // 5 * 1.1 = 5.5 s sorting
      const SORT_END = 5.5;
      const HOLD_END = 8.4; // 2.9 s readable hold
      const cycT = (step === 1 ? t : tau) % CYCLE;

      let stencilDx = 0;
      let activeTripleIdx = 0;
      let landedCount = 0;
      let activeGate = -1;
      let gateAngle = 0;
      let highlightChannel = -1;

      if (cycT < SORT_END) {
        const k = Math.min(4, Math.floor(cycT / SLOT_DUR));
        const u = (cycT - k * SLOT_DUR) / SLOT_DUR; // 0..1 within this triple
        const tr = s.TRIPLES[k];
        activeTripleIdx = k;

        const prevDx = k > 0 ? (k - 1) * 116 : 0;
        const targetDx = k * 116;

        // 0.00..0.24: stencil slides to triple k
        if (u < 0.24) {
          stencilDx = lerp(prevDx, targetDx, ease(u / 0.24));
          s.puck.setAttribute('opacity', '0');
          landedCount = k;
        } else {
          stencilDx = targetDx;
          const nozzleX = 421 + targetDx;
          const destX = s.CHAN_X[tr.channel];
          const destY = s.TILE_SLOT_Y[tr.slot];
          setPuckPattern(tr.ranks);

          if (u < 0.48) {
            // Drop from stencil nozzle (y=430) to sorting manifold rail (y=548)
            const p = ease((u - 0.24) / 0.24);
            const py = lerp(430, 558, p);
            s.puck.setAttribute('transform', `translate(${(nozzleX + 58).toFixed(1)} ${py.toFixed(1)})`);
            s.puck.setAttribute('opacity', Math.min(1, p * 3).toFixed(2));
            landedCount = k;
          } else if (u < 0.78) {
            // Glide smoothly along manifold rail to target channel
            const p = ease((u - 0.48) / 0.3);
            const px = lerp(nozzleX + 58, destX, p);
            s.puck.setAttribute('transform', `translate(${px.toFixed(1)} 558)`);
            s.puck.setAttribute('opacity', '1');
            landedCount = k;
            if (p > 0.7) {
              activeGate = tr.channel;
              gateAngle = ease((p - 0.7) / 0.3) * 58;
            }
          } else if (u < 0.96) {
            // Drop through funnel into channel slot
            const p = ease((u - 0.78) / 0.18);
            const py = lerp(558, destY, p);
            s.puck.setAttribute('transform', `translate(${destX.toFixed(1)} ${py.toFixed(1)})`);
            s.puck.setAttribute('opacity', '1');
            activeGate = tr.channel;
            gateAngle = (1 - Math.max(0, (p - 0.5) / 0.5)) * 58;
            landedCount = k;
          } else {
            // Tile locks in
            s.puck.setAttribute('opacity', '0');
            landedCount = k + 1;
            highlightChannel = tr.channel;
          }
        }
      } else if (cycT < HOLD_END) {
        // Hold finished state (2.9 s)
        stencilDx = 4 * 116;
        activeTripleIdx = 4;
        landedCount = 5;
        s.puck.setAttribute('opacity', '0');
      } else {
        // Smooth reset back to start (0.6 s)
        const r = ease((cycT - HOLD_END) / (CYCLE - HOLD_END));
        stencilDx = lerp(4 * 116, 0, r);
        activeTripleIdx = r < 0.5 ? 4 : 0;
        landedCount = 5;
        s.puck.setAttribute('opacity', '0');
      }

      const resetFade =
        cycT >= HOLD_END ? 1 - ease((cycT - HOLD_END) / (CYCLE - HOLD_END)) : 1;

      updateStencil(stencilDx, activeTripleIdx);

      // Update diverter gates
      for (let c = 0; c < s.gateEls.length; c++) {
        const ang = c === activeGate ? gateAngle : 0;
        s.gateEls[c].g.setAttribute(
          'transform',
          `translate(${s.gateEls[c].cx - 14} 560) rotate(${ang.toFixed(1)})`
        );
      }

      // Update stacked tiles
      for (let k = 0; k < s.tileEls.length; k++) {
        const tile = s.tileEls[k];
        if (k < landedCount) {
          const isRecent = k === landedCount - 1 && cycT < SORT_END;
          const settle = isRecent ? Math.sin(Math.min(1, ((cycT % SLOT_DUR) - 0.96) / 0.04) * Math.PI) * 3 : 0;
          tile.g.setAttribute(
            'transform',
            `translate(${tile.cx} ${(tile.cy + settle).toFixed(1)})`
          );
          tile.g.setAttribute('opacity', resetFade.toFixed(2));
          tile.rect.setAttribute(
            'stroke',
            tile.triple.channel === highlightChannel ? 'var(--sk-accent)' : 'var(--sk-blue-line)'
          );
          tile.rect.setAttribute(
            'fill',
            tile.triple.channel === highlightChannel ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)'
          );
        } else {
          tile.g.setAttribute('opacity', '0');
        }
      }

      // Update channel counts
      const counts = s.CUMULATIVE_COUNTS[landedCount];
      for (let c = 0; c < s.countEls.length; c++) {
        const val = resetFade < 0.15 ? 0 : counts[c];
        s.countEls[c].textContent = String(val);
        s.countEls[c].setAttribute(
          'fill',
          c === highlightChannel
            ? 'var(--sk-accent)'
            : val > 0
            ? 'var(--sk-navy)'
            : 'var(--sk-pale-border)'
        );
      }

      if (step === 1) {
        // Step 1: entropy not yet computed
        setFlowBeads(false, 0);
        setEntropyGauge(0, false, 0);
        setUniformGauge(0, 0);
      } else {
        // Step 3: live accumulating entropy vs. constant uniform maximum
        const liveH = s.CUMULATIVE_H[landedCount];
        const showVal = landedCount > 0 && resetFade >= 0.15;
        setFlowBeads(landedCount > 0 && resetFade >= 0.15, 0.75);
        setEntropyGauge(liveH, showVal, 0);
        setUniformGauge(1, 1);
      }
      return;
    }

    // =========================================================================
    // STEP 2: Completed counts flow into entropy scale + uniform 6-slot comparison
    // =========================================================================
    // Keep all 5 tiles cleanly stacked in their channels
    for (let k = 0; k < s.tileEls.length; k++) {
      const tile = s.tileEls[k];
      tile.g.setAttribute('transform', `translate(${tile.cx} ${tile.cy})`);
      tile.g.setAttribute('opacity', '1');
      tile.rect.setAttribute('stroke', 'var(--sk-blue-line)');
      tile.rect.setAttribute('fill', 'var(--sk-pale-strong)');
    }
    for (let c = 0; c < s.countEls.length; c++) {
      const val = s.FINAL_COUNTS[c];
      s.countEls[c].textContent = String(val);
      s.countEls[c].setAttribute('fill', val > 0 ? 'var(--sk-navy)' : 'var(--sk-pale-border)');
    }
    for (let c = 0; c < s.gateEls.length; c++) {
      s.gateEls[c].g.setAttribute('transform', `translate(${s.gateEls[c].cx - 14} 560)`);
    }
    s.puck.setAttribute('opacity', '0');

    // Gentle continuous stencil patrol across the 5 triples (8 s round-trip)
    const patrol = (Math.sin(tau * 0.78 - Math.PI / 2) + 1) * 0.5; // 0..1
    const patrolDx = patrol * 4 * 116;
    const nearestTriple = Math.min(4, Math.max(0, Math.round(patrol * 4)));
    updateStencil(patrolDx, nearestTriple);

    // Probability beads flow continuously into the entropy gauge
    setFlowBeads(true, 0.85);

    // Observed entropy rises smoothly to 1.52 bit over 1.4 s
    const hProg = ease(tau / 1.4);
    const curH = s.H_OBS * hProg;
    setEntropyGauge(curH, hProg >= 1, 0);

    // Parallel uniform 6-channel comparison illuminates and fills to log2(6) = 2.58 bit
    const uAppear = ease((tau - 0.25) / 0.8);
    const uFill = ease((tau - 0.45) / 1.3);
    setUniformGauge(lerp(0.24, 1, uAppear), uFill);
  },

  dispose() {
    this._s = null;
  },
});
