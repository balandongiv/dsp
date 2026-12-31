Scene.register('swing-middle', {
  _refs: null,
  _step: 1,
  _leftBeads: null,
  _rightBeads: null,
  _leftBeadFill: null,
  _rightBeadFill: null,
  _lastLeftX: null,
  _lastRightX: null,
  _lastStep2Op: -1,
  _lastLeftTallyW: -1,
  _lastRightTallyW: -1,

  // Exact physics parameters: period ratio = sqrt(L1 / L2) = sqrt(225 / 100) = 1.5
  _cfg: {
    L1: 225,
    L2: 100,
    reach: 80,
    pivotLeftX: 640,
    pivotRightX: 1280,
    pivotY: 464,
    T1: 3.6,
    T2: 2.4,
    beadCount: 10,
    beadSpacing: 13,
    beadEdgeOffset: 142,
    beadInnerOffset: 25,
    beadSlideDur: 0.22,
    beadHoldDur: 0.40,
    beadResetDur: 0.42,
    beadStagger: 0.015,
    maxTallyBarW: 146,
  },

  _ns: 'http://www.w3.org/2000/svg',

  _el(tag, attrs, parent) {
    const node = document.createElementNS(this._ns, tag);
    for (const k in attrs) {
      node.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(node);
    return node;
  },

  _clear(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  },

  _clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  },

  _easeOutCubic(x) {
    const u = 1 - this._clamp(x, 0, 1);
    return 1 - u * u * u;
  },

  _easeInOutCubic(x) {
    const u = this._clamp(x, 0, 1);
    return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  },

  _buildFencePosts(container) {
    this._clear(container);
    for (let x = 24; x < 1920; x += 96) {
      this._el('rect', {
        x: x - 6,
        y: 582,
        width: 12,
        height: 60,
        rx: 2,
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.4',
      }, container);
      this._el('polygon', {
        points: `${x - 8},582 ${x},575 ${x + 8},582`,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2',
        'stroke-linejoin': 'round',
      }, container);
      this._el('circle', {
        cx: x,
        cy: 597,
        r: 1.6,
        fill: 'var(--sk-blue-line)',
      }, container);
      this._el('circle', {
        cx: x,
        cy: 623,
        r: 1.6,
        fill: 'var(--sk-blue-line)',
      }, container);
    }
  },

  _buildSpokes(container, count) {
    this._clear(container);
    for (let i = 0; i < count; i++) {
      const ang = (i * Math.PI * 2) / count;
      const x2 = (Math.cos(ang) * 28).toFixed(1);
      const y2 = (Math.sin(ang) * 28).toFixed(1);
      this._el('line', {
        x1: 0,
        y1: 0,
        x2,
        y2,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.6',
      }, container);
    }
  },

  _buildChain(container, topX, botX, totalLen, strokeColor) {
    this._clear(container);
    const linkStep = 13.5;
    const count = Math.max(4, Math.floor((totalLen - 8) / linkStep));
    const dx = (botX - topX) / count;
    const dy = (totalLen - 6) / count;
    for (let i = 0; i < count; i++) {
      const cx = topX + dx * (i + 0.5);
      const cy = 4 + dy * (i + 0.5);
      if (i % 2 === 0) {
        this._el('rect', {
          x: (cx - 3.2).toFixed(1),
          y: (cy - 5.2).toFixed(1),
          width: 6.4,
          height: 10.4,
          rx: 3.1,
          fill: 'none',
          stroke: strokeColor,
          'stroke-width': '2.3',
        }, container);
      } else {
        this._el('line', {
          x1: cx.toFixed(1),
          y1: (cy - 5).toFixed(1),
          x2: cx.toFixed(1),
          y2: (cy + 5).toFixed(1),
          stroke: strokeColor,
          'stroke-width': '3',
          'stroke-linecap': 'round',
        }, container);
      }
    }
  },

  _buildBeads(container, centerX) {
    this._clear(container);
    const beads = [];
    const fills = [];
    const cfg = this._cfg;
    for (let i = 0; i < cfg.beadCount; i++) {
      const x = centerX - cfg.beadEdgeOffset + i * cfg.beadSpacing;
      const g = this._el('g', {
        transform: `translate(${x.toFixed(1)} 766)`,
      }, container);
      const body = this._el('rect', {
        x: -5.5,
        y: -9,
        width: 11,
        height: 18,
        rx: 5,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2',
      }, g);
      this._el('line', {
        x1: -1.8,
        y1: -5,
        x2: -1.8,
        y2: 5,
        stroke: 'var(--sk-card)',
        'stroke-width': '1.6',
        'stroke-linecap': 'round',
        opacity: '0.65',
      }, g);
      beads.push({ group: g, body });
      fills.push('var(--sk-blue-mid)');
    }
    return { beads, fills };
  },

  _buildGrassTufts(container) {
    this._clear(container);
    const spots = [
      { x: 48, y: 654 }, { x: 146, y: 652 }, { x: 268, y: 650 },
      { x: 356, y: 682 }, { x: 960, y: 652 }, { x: 1584, y: 656 },
      { x: 1712, y: 650 }, { x: 1862, y: 654 }, { x: 1824, y: 742 },
      { x: 132, y: 814 }, { x: 288, y: 826 }, { x: 1648, y: 794 },
    ];
    for (let i = 0; i < spots.length; i++) {
      const s = spots[i];
      this._el('path', {
        d: `M${s.x - 8} ${s.y} Q${s.x - 10} ${s.y - 12} ${s.x - 13} ${s.y - 15} M${s.x} ${s.y} Q${s.x + 1} ${s.y - 14} ${s.x + 2} ${s.y - 18} M${s.x + 8} ${s.y} Q${s.x + 11} ${s.y - 11} ${s.x + 14} ${s.y - 14}`,
        fill: 'none',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.2',
        'stroke-linecap': 'round',
      }, container);
    }
  },

  _buildChalkAndSand(chalkNode, sandNode) {
    this._clear(chalkNode);
    const chalkPts = [
      [629, 722], [651, 728], [631, 741], [652, 747], [634, 750], [648, 721],
      [1269, 723], [1291, 727], [1272, 742], [1290, 749], [1270, 749], [1288, 721],
    ];
    for (let i = 0; i < chalkPts.length; i++) {
      this._el('circle', {
        cx: chalkPts[i][0],
        cy: chalkPts[i][1],
        r: i % 2 === 0 ? 1.8 : 1.4,
        fill: 'var(--sk-accent)',
        opacity: '0.65',
      }, chalkNode);
    }

    this._clear(sandNode);
    const pebbles = [
      [118, 744], [134, 738], [156, 748], [218, 740], [236, 750],
      [278, 748], [312, 740], [328, 749], [198, 728], [262, 724],
    ];
    for (let i = 0; i < pebbles.length; i++) {
      this._el('circle', {
        cx: pebbles[i][0],
        cy: pebbles[i][1],
        r: i % 3 === 0 ? 2.2 : 1.6,
        fill: 'var(--sk-pale-border)',
      }, sandNode);
    }
  },

  setup(api) {
    const q = (id) => api.slide.querySelector(`#swing-middle-${id}`);
    this._refs = {
      cloud1: q('cloud-1'),
      cloud2: q('cloud-2'),
      cloud3: q('cloud-3'),
      canopyL1: q('canopy-l1'),
      canopyL2: q('canopy-l2'),
      canopyR1: q('canopy-r1'),
      canopyR2: q('canopy-r2'),
      birdBody: q('bird-body'),
      swingLeft: q('swing-left'),
      leftHair: q('left-hair'),
      leftLegs: q('left-legs'),
      leftBody: q('left-body'),
      leftHandFront: q('left-hand-front'),
      shadowLeft: q('shadow-left'),
      leftRipple: q('left-ripple'),
      leftRipple2: q('left-ripple2'),
      leftTallyBar: q('left-tally-bar'),
      swingRight: q('swing-right'),
      rightHair: q('right-hair'),
      rightLegs: q('right-legs'),
      rightBody: q('right-body'),
      rightHandFront: q('right-hand-front'),
      shadowRight: q('shadow-right'),
      rightRipple: q('right-ripple'),
      rightRipple2: q('right-ripple2'),
      rightTallyBar: q('right-tally-bar'),
      step2Fx: q('step2-fx'),
    };

    this._buildFencePosts(q('fence-posts'));
    this._buildSpokes(q('bike-spokes-r'), 12);
    this._buildSpokes(q('bike-spokes-f'), 12);
    this._buildChain(q('left-chain-back'), -3, -10, this._cfg.L1, 'var(--sk-blue-line)');
    this._buildChain(q('left-chain-front'), 3, 5, this._cfg.L1 - 24, 'var(--sk-navy)');
    this._buildChain(q('right-chain-back'), 3, 10, this._cfg.L2, 'var(--sk-blue-line)');
    this._buildChain(q('right-chain-front'), -3, -4, this._cfg.L2 - 22, 'var(--sk-navy)');
    this._buildGrassTufts(q('grass-tufts'));
    this._buildChalkAndSand(q('chalk-stipples'), q('sand-pebbles'));

    const leftBuilt = this._buildBeads(q('left-beads'), this._cfg.pivotLeftX);
    this._leftBeads = leftBuilt.beads;
    this._leftBeadFill = leftBuilt.fills;
    this._lastLeftX = this._leftBeads.map((_, i) => this._cfg.pivotLeftX - this._cfg.beadEdgeOffset + i * this._cfg.beadSpacing);

    const rightBuilt = this._buildBeads(q('right-beads'), this._cfg.pivotRightX);
    this._rightBeads = rightBuilt.beads;
    this._rightBeadFill = rightBuilt.fills;
    this._lastRightX = this._rightBeads.map((_, i) => this._cfg.pivotRightX - this._cfg.beadEdgeOffset + i * this._cfg.beadSpacing);

    this._lastStep2Op = -1;
    this._lastLeftTallyW = -1;
    this._lastRightTallyW = -1;
    this._step = 1;
    this._refs.step2Fx.setAttribute('opacity', '0');
    this._refs.leftTallyBar.setAttribute('opacity', '0');
    this._refs.rightTallyBar.setAttribute('opacity', '0');
  },

  step(n, api) {
    this._step = n >= 2 ? 2 : 1;
    if (this._step === 1 && this._refs) {
      this._refs.step2Fx.setAttribute('opacity', '0');
      this._refs.leftTallyBar.setAttribute('opacity', '0');
      this._refs.rightTallyBar.setAttribute('opacity', '0');
      this._lastStep2Op = 0;
    }
  },

  // Compute bead progress (0 = left side waiting, 1 = right side crossed) as a pure function of t
  _updateBeadCounter(beads, fills, lastX, centerX, tSafe, period, tallyBar, lastTallyKey, step2Op) {
    const cfg = this._cfg;
    const halfPeriod = period / 2;
    const u = (2 * tSafe) / period + 0.5;
    const totalPasses = Math.floor(u);
    const timeSincePass = (u - totalPasses) * halfPeriod;
    const N = cfg.beadCount;
    let rightSum = 0;

    for (let i = 0; i < N; i++) {
      // Beads move from right-most waiting slot (i = 9) first, stacking at right wall (slot 9)
      const rank = N - 1 - i; // 0 = first to cross, 9 = last (10th) to cross
      const xWait = centerX - cfg.beadEdgeOffset + i * cfg.beadSpacing;
      const xCross = centerX + cfg.beadEdgeOffset - rank * cfg.beadSpacing;
      let p = 0;

      if (totalPasses >= 1) {
        const mod = ((totalPasses - 1) % N) + 1; // 1..10
        if (mod < N) {
          if (rank < mod - 1) {
            p = 1;
          } else if (rank === mod - 1) {
            p = this._easeOutCubic(timeSincePass / cfg.beadSlideDur);
          } else {
            p = 0;
          }
        } else {
          // 10th bead crosses, holds briefly showing all 10, then all 10 sweep smoothly back left
          if (timeSincePass < cfg.beadSlideDur) {
            p = rank < N - 1 ? 1 : this._easeOutCubic(timeSincePass / cfg.beadSlideDur);
          } else if (timeSincePass < cfg.beadSlideDur + cfg.beadHoldDur) {
            p = 1;
          } else {
            const resetStart = cfg.beadSlideDur + cfg.beadHoldDur + (N - 1 - rank) * cfg.beadStagger;
            const rt = (timeSincePass - resetStart) / cfg.beadResetDur;
            p = 1 - this._easeInOutCubic(rt);
          }
        }
      }

      rightSum += p;
      const x = xWait + (xCross - xWait) * p;
      if (Math.abs(x - lastX[i]) > 0.08) {
        beads[i].group.setAttribute('transform', `translate(${x.toFixed(1)} 766)`);
        lastX[i] = x;
      }

      const wantFill = p > 0.42 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
      if (fills[i] !== wantFill) {
        beads[i].body.setAttribute('fill', wantFill);
        fills[i] = wantFill;
      }
    }

    const barW = (rightSum / N) * cfg.maxTallyBarW;
    if (step2Op > 0.005) {
      if (Math.abs(barW - this[lastTallyKey]) > 0.3) {
        tallyBar.setAttribute('width', barW.toFixed(1));
        this[lastTallyKey] = barW;
      }
      tallyBar.setAttribute('opacity', step2Op.toFixed(3));
    } else if (this[lastTallyKey] !== 0) {
      tallyBar.setAttribute('opacity', '0');
      this[lastTallyKey] = 0;
    }

    return { totalPasses, timeSincePass };
  },

  _updateRipple(ring, soft, timeSincePass, totalPasses, baseRx, baseRy) {
    if (totalPasses < 1 || timeSincePass > 0.46) {
      ring.setAttribute('opacity', '0');
      soft.setAttribute('opacity', '0');
      return;
    }
    const p = this._easeOutCubic(timeSincePass / 0.46);
    const fade = (1 - p) * 0.9;
    ring.setAttribute('rx', (baseRx + p * 34).toFixed(1));
    ring.setAttribute('ry', (baseRy + p * 11).toFixed(1));
    ring.setAttribute('opacity', fade.toFixed(3));
    soft.setAttribute('rx', (baseRx * 0.8 + p * 22).toFixed(1));
    soft.setAttribute('ry', (baseRy * 0.8 + p * 8).toFixed(1));
    soft.setAttribute('opacity', ((1 - p) * 0.72).toFixed(3));
  },

  draw(api, t) {
    const r = this._refs;
    if (!r) return;
    const cfg = this._cfg;
    const tSafe = Math.max(0, t || 0);

    // Smooth Step 2 fade without restarting motion
    let step2Op = 0;
    if (this._step >= 2) {
      const started = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      step2Op = this._easeOutCubic((tSafe - started) / 0.42);
    }
    if (Math.abs(step2Op - this._lastStep2Op) > 0.004) {
      r.step2Fx.setAttribute('opacity', step2Op.toFixed(3));
      this._lastStep2Op = step2Op;
    }

    // 1. Main motion: both pendulums released simultaneously from matched reach (+80 px)
    const w1 = (2 * Math.PI) / cfg.T1;
    const w2 = (2 * Math.PI) / cfg.T2;
    const x1 = cfg.reach * Math.cos(w1 * tSafe);
    const x2 = cfg.reach * Math.cos(w2 * tSafe);
    const v1 = -Math.sin(w1 * tSafe); // normalized velocity [-1..1]
    const v2 = -Math.sin(w2 * tSafe);

    const deg1 = -(Math.asin(x1 / cfg.L1) * 180) / Math.PI;
    const deg2 = -(Math.asin(x2 / cfg.L2) * 180) / Math.PI;
    r.swingLeft.setAttribute('transform', `translate(${cfg.pivotLeftX} ${cfg.pivotY}) rotate(${deg1.toFixed(2)})`);
    r.swingRight.setAttribute('transform', `translate(${cfg.pivotRightX} ${cfg.pivotY}) rotate(${deg2.toFixed(2)})`);

    // 2. Consequence: hair trailing, legs kicking/lagging, subtle breathing
    const breath1 = Math.sin(tSafe * 1.9) * 0.6;
    const breath2 = Math.sin(tSafe * 2.3 + 1.1) * 0.6;
    const leftHairDeg = -v1 * 18 + Math.sin(tSafe * 3.1) * 2.5;
    const rightHairDeg = -v2 * 22 + Math.sin(tSafe * 3.7 + 0.8) * 3;
    const leftLegDeg = -v1 * 17 - 4;
    const rightLegDeg = -v2 * 20 + 4;

    r.leftHair.setAttribute('transform', `translate(-14 -59) rotate(${leftHairDeg.toFixed(1)})`);
    r.leftLegs.setAttribute('transform', `translate(15 -2) rotate(${leftLegDeg.toFixed(1)})`);
    r.leftBody.setAttribute('transform', `translate(0 ${breath1.toFixed(2)})`);

    r.rightHair.setAttribute('transform', `translate(13 -54) rotate(${rightHairDeg.toFixed(1)})`);
    r.rightLegs.setAttribute('transform', `translate(-14 -2) rotate(${rightLegDeg.toFixed(1)})`);
    r.rightBody.setAttribute('transform', `translate(0 ${breath2.toFixed(2)})`);

    // Ground shadows follow seat x and shrink/fade as seats rise above ground
    const rise1 = cfg.L1 - Math.sqrt(Math.max(0, cfg.L1 * cfg.L1 - x1 * x1));
    const rise2 = cfg.L2 - Math.sqrt(Math.max(0, cfg.L2 * cfg.L2 - x2 * x2));
    r.shadowLeft.setAttribute('cx', (cfg.pivotLeftX + x1).toFixed(1));
    r.shadowLeft.setAttribute('rx', (44 - rise1 * 0.45).toFixed(1));
    r.shadowLeft.setAttribute('opacity', this._clamp(0.56 - rise1 * 0.008, 0.25, 0.56).toFixed(3));

    r.shadowRight.setAttribute('cx', (cfg.pivotRightX + x2).toFixed(1));
    r.shadowRight.setAttribute('rx', (34 - rise2 * 0.22).toFixed(1));
    r.shadowRight.setAttribute('opacity', this._clamp(0.38 - rise2 * 0.004, 0.16, 0.38).toFixed(3));

    // Bead counters + crossing chalk ripples
    const leftState = this._updateBeadCounter(
      this._leftBeads, this._leftBeadFill, this._lastLeftX,
      cfg.pivotLeftX, tSafe, cfg.T1, r.leftTallyBar, '_lastLeftTallyW', step2Op
    );
    const rightState = this._updateBeadCounter(
      this._rightBeads, this._rightBeadFill, this._lastRightX,
      cfg.pivotRightX, tSafe, cfg.T2, r.rightTallyBar, '_lastRightTallyW', step2Op
    );

    this._updateRipple(r.leftRipple, r.leftRipple2, leftState.timeSincePass, leftState.totalPasses, 16, 7);
    this._updateRipple(r.rightRipple, r.rightRipple2, rightState.timeSincePass, rightState.totalPasses, 16, 7);

    // 3. Quiet independent rhythms: clouds, tree canopies, perched bird
    const c1x = 210 + Math.sin(tSafe * 0.09) * 28;
    const c2x = 920 + Math.sin(tSafe * 0.07 + 1.5) * 34;
    const c3x = 1680 + Math.sin(tSafe * 0.08 + 3.0) * 26;
    r.cloud1.setAttribute('transform', `translate(${c1x.toFixed(1)} 388)`);
    r.cloud2.setAttribute('transform', `translate(${c2x.toFixed(1)} 402)`);
    r.cloud3.setAttribute('transform', `translate(${c3x.toFixed(1)} 412)`);

    r.canopyL1.setAttribute('transform', `rotate(${(Math.sin(tSafe * 0.9) * 1.1).toFixed(2)} 66 530)`);
    r.canopyL2.setAttribute('transform', `rotate(${(Math.sin(tSafe * 1.15 + 1.2) * 1.3).toFixed(2)} 248 548)`);
    r.canopyR1.setAttribute('transform', `rotate(${(Math.sin(tSafe * 1.05 + 2.1) * 1.2).toFixed(2)} 1622 552)`);
    r.canopyR2.setAttribute('transform', `rotate(${(Math.sin(tSafe * 0.82 + 0.6) * 1.0).toFixed(2)} 1826 530)`);

    // Bird bobs gently every few seconds
    const birdCycle = Math.sin(tSafe * 1.7);
    const birdTilt = birdCycle > 0.72 ? (birdCycle - 0.72) * 18 : 0;
    const birdHop = birdCycle > 0.82 ? -(birdCycle - 0.82) * 14 : 0;
    r.birdBody.setAttribute('transform', `translate(0 ${birdHop.toFixed(2)}) rotate(${birdTilt.toFixed(1)} 0 4)`);
  },

  dispose() {
    this._refs = null;
    this._leftBeads = null;
    this._rightBeads = null;
    this._leftBeadFill = null;
    this._rightBeadFill = null;
    this._lastLeftX = null;
    this._lastRightX = null;
  },
});
