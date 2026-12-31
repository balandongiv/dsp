Scene.register('why-centre', {
  _state: null,

  _ns: 'http://www.w3.org/2000/svg',

  _el(tag, attrs, parent) {
    const node = document.createElementNS(this._ns, tag);
    if (attrs) {
      for (const key in attrs) {
        node.setAttribute(key, String(attrs[key]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  },

  _smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  },

  _gustAtX(x, frontX, enable) {
    if (enable <= 0.001) return 0;
    const d = frontX - x;
    const sigma = d < 0 ? 115 : 235;
    const raw = Math.exp(-((d * d) / (sigma * sigma)));
    return raw * enable;
  },

  _describeArc(cx, cy, r, frac) {
    const clamped = Math.max(0.0001, Math.min(0.9999, frac));
    const endAngle = clamped * Math.PI * 2 - Math.PI / 2;
    const sx = cx;
    const sy = cy - r;
    const ex = cx + r * Math.cos(endAngle);
    const ey = cy + r * Math.sin(endAngle);
    const largeArc = clamped > 0.5 ? 1 : 0;
    return `M${sx.toFixed(1)} ${sy.toFixed(1)} A${r} ${r} 0 ${largeArc} 1 ${ex.toFixed(1)} ${ey.toFixed(1)}`;
  },

  _describeSector(cx, cy, r, frac) {
    if (frac <= 0.0005) return `M${cx} ${cy} Z`;
    if (frac >= 0.999) {
      return `M${cx} ${cy - r} A${r} ${r} 0 1 1 ${(cx - 0.1).toFixed(1)} ${cy - r} Z`;
    }
    const arc = this._describeArc(cx, cy, r, frac);
    return `M${cx} ${cy} L${cx} ${cy - r} ${arc.slice(arc.indexOf('A'))} Z`;
  },

  _buildStaticDetails(root) {
    const ticksGroup = root.querySelector('#why-centre-clock-ticks');
    if (ticksGroup && ticksGroup.children.length === 0) {
      const cx = 1152;
      const cy = 480;
      for (let i = 0; i < 60; i++) {
        const angle = (i / 60) * Math.PI * 2 - Math.PI / 2;
        const isMajor = i % 5 === 0;
        const isQuarter = i % 15 === 0;
        const rOut = 87;
        const rIn = isQuarter ? 69 : isMajor ? 73 : 80;
        const x1 = cx + rIn * Math.cos(angle);
        const y1 = cy + rIn * Math.sin(angle);
        const x2 = cx + rOut * Math.cos(angle);
        const y2 = cy + rOut * Math.sin(angle);
        this._el('line', {
          x1: x1.toFixed(1),
          y1: y1.toFixed(1),
          x2: x2.toFixed(1),
          y2: y2.toFixed(1),
          stroke: isMajor ? 'var(--sk-navy)' : 'var(--sk-pale-border)',
          'stroke-width': isQuarter ? '5' : isMajor ? '3.5' : '2',
          'stroke-linecap': 'round',
        }, ticksGroup);
      }
    }

    const railGroup = root.querySelector('#why-centre-railing');
    if (railGroup && railGroup.querySelectorAll('rect').length === 0) {
      const postXs = [1066, 1210, 1344, 1446, 1585, 1732, 1882];
      for (let i = 0; i < postXs.length; i++) {
        this._el('rect', {
          x: postXs[i] - 4,
          y: 742,
          width: 8,
          height: 36,
          rx: 2,
          fill: 'var(--sk-pale)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 2.5,
        }, railGroup);
        this._el('circle', {
          cx: postXs[i],
          cy: 744,
          r: 3,
          fill: 'var(--sk-blue-line)',
        }, railGroup);
      }
    }

    const rungsGroup = root.querySelector('#why-centre-mast-rungs');
    if (rungsGroup && rungsGroup.children.length === 0) {
      for (let i = 0; i < 8; i++) {
        const y = 736 - i * 38;
        const side = i % 2 === 0 ? -1 : 1;
        const xBase = 1385 + side * 8;
        const xEnd = 1385 + side * 24;
        this._el('path', {
          d: `M${xBase} ${y} H${xEnd} V${y - 6}`,
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 2.8,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        }, rungsGroup);
      }
    }

    const grommetsGroup = root.querySelector('#why-centre-sock-grommets');
    if (grommetsGroup && grommetsGroup.children.length === 0) {
      for (let i = 0; i < 7; i++) {
        const frac = i / 6;
        const ang = -Math.PI / 2 + frac * Math.PI;
        const gx = 1434 - 10 * Math.cos(ang);
        const gy = 304 + 34 * Math.sin(ang);
        this._el('circle', {
          cx: gx.toFixed(1),
          cy: gy.toFixed(1),
          r: 2.6,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 1.8,
        }, grommetsGroup);
      }
    }

    const palms = [
      { id: '#why-centre-palm-left', bx: 24, by: 800, h: 124, w: 16, segs: 6, stroke: 'var(--sk-navy)' },
      { id: '#why-centre-palm-mid', bx: 1304, by: 776, h: 154, w: 15, segs: 7, stroke: 'var(--sk-blue-line)' },
      { id: '#why-centre-palm-right-1', bx: 1768, by: 784, h: 230, w: 20, segs: 9, stroke: 'var(--sk-navy)' },
      { id: '#why-centre-palm-right-2', bx: 1858, by: 788, h: 140, w: 14, segs: 6, stroke: 'var(--sk-navy)' },
    ];
    for (let p = 0; p < palms.length; p++) {
      const cfg = palms[p];
      const pg = root.querySelector(cfg.id);
      if (pg && !pg.querySelector('[data-bark="1"]')) {
        const bg = this._el('g', { 'data-bark': '1', fill: 'none', stroke: cfg.stroke, 'stroke-width': 2, 'stroke-linecap': 'round' });
        const crown = pg.querySelector('[id$="-crown"]');
        pg.insertBefore(bg, crown);
        for (let s = 1; s < cfg.segs; s++) {
          this._el('line', { x1: cfg.bx, y1: cfg.by, x2: cfg.bx + 6, y2: cfg.by }, bg);
        }
      }
    }
  },

  setup(api) {
    const root = api.slide;
    this._buildStaticDetails(root);

    const calmIds = [
      { id: '#why-centre-rl-0', seg: 170, speed: 240, phase: 0.0 },
      { id: '#why-centre-rl-1', seg: 220, speed: 280, phase: 0.34 },
      { id: '#why-centre-rl-2', seg: 150, speed: 210, phase: 0.72 },
      { id: '#why-centre-ru-0', seg: 165, speed: 260, phase: 0.08 },
      { id: '#why-centre-ru-1', seg: 205, speed: 295, phase: 0.42 },
      { id: '#why-centre-ru-2', seg: 175, speed: 270, phase: 0.78 },
      { id: '#why-centre-ru-3', seg: 155, speed: 245, phase: 0.22 },
      { id: '#why-centre-ru-4', seg: 140, speed: 225, phase: 0.61 },
      { id: '#why-centre-rm-0', seg: 160, speed: 230, phase: 0.16 },
      { id: '#why-centre-rm-1', seg: 190, speed: 255, phase: 0.52 },
      { id: '#why-centre-rm-2', seg: 145, speed: 215, phase: 0.86 },
    ];
    const calmRibbons = [];
    for (let i = 0; i < calmIds.length; i++) {
      const item = calmIds[i];
      const node = root.querySelector(item.id);
      if (node) {
        const len = node.getTotalLength();
        node.setAttribute('stroke-dasharray', `${item.seg} ${len.toFixed(1)}`);
        calmRibbons.push({ node, len, seg: item.seg, speed: item.speed, phase: item.phase });
      }
    }

    const gustDefs = [
      { id: '#why-centre-gl-0', seg: 320, delay: 0.0 },
      { id: '#why-centre-gl-1', seg: 290, delay: 0.07 },
      { id: '#why-centre-gl-2', seg: 350, delay: 0.03 },
      { id: '#why-centre-gl-3', seg: 310, delay: 0.12 },
      { id: '#why-centre-gl-4', seg: 260, delay: 0.15 },
    ];
    const gustRibbons = [];
    for (let i = 0; i < gustDefs.length; i++) {
      const g = gustDefs[i];
      const node = root.querySelector(g.id);
      if (node) {
        const len = node.getTotalLength();
        node.setAttribute('stroke-dasharray', `${g.seg} ${(len + 200).toFixed(1)}`);
        gustRibbons.push({ node, len, seg: g.seg, delay: g.delay });
      }
    }

    const sockBands = [];
    for (let i = 0; i < 5; i++) {
      sockBands.push({
        main: root.querySelector(`#why-centre-sb-${i}`),
        shade: root.querySelector(`#why-centre-ss-${i}`),
      });
    }

    const palmCfg = [
      {
        id: '#why-centre-palm-left',
        bx: 24, by: 800, baseLean: 24, gustLean: 22, h: 124, w: 16, segs: 6,
        trunk: root.querySelector('#why-centre-pl-trunk'),
        outline: root.querySelector('#why-centre-pl-outline'),
        crown: root.querySelector('#why-centre-pl-crown'),
        fBack: root.querySelector('#why-centre-pl-f-back'),
        fFront: root.querySelector('#why-centre-pl-f-front'),
        phase: 0.2,
      },
      {
        id: '#why-centre-palm-mid',
        bx: 1304, by: 776, baseLean: 32, gustLean: 26, h: 154, w: 15, segs: 7,
        trunk: root.querySelector('#why-centre-pm-trunk'),
        outline: root.querySelector('#why-centre-pm-outline'),
        crown: root.querySelector('#why-centre-pm-crown'),
        fBack: root.querySelector('#why-centre-pm-f-back'),
        fFront: root.querySelector('#why-centre-pm-f-front'),
        phase: 1.4,
      },
      {
        id: '#why-centre-palm-right-1',
        bx: 1768, by: 784, baseLean: 52, gustLean: 40, h: 230, w: 20, segs: 9,
        trunk: root.querySelector('#why-centre-pr1-trunk'),
        outline: root.querySelector('#why-centre-pr1-outline'),
        crown: root.querySelector('#why-centre-pr1-crown'),
        fBack: root.querySelector('#why-centre-pr1-f-back'),
        fFront: root.querySelector('#why-centre-pr1-f-front'),
        phase: 2.3,
      },
      {
        id: '#why-centre-palm-right-2',
        bx: 1858, by: 788, baseLean: 38, gustLean: 28, h: 140, w: 14, segs: 6,
        trunk: root.querySelector('#why-centre-pr2-trunk'),
        outline: root.querySelector('#why-centre-pr2-outline'),
        crown: root.querySelector('#why-centre-pr2-crown'),
        fBack: root.querySelector('#why-centre-pr2-f-back'),
        fFront: root.querySelector('#why-centre-pr2-f-front'),
        phase: 3.1,
      },
    ];
    for (let i = 0; i < palmCfg.length; i++) {
      const pg = root.querySelector(palmCfg[i].id);
      palmCfg[i].barkLines = pg ? pg.querySelectorAll('[data-bark="1"] line') : [];
    }

    const grassCfg = [
      { node: root.querySelector('#why-centre-grass-left'), x: 46, y: 792, base: 4, amp: 5, gust: 22, p: 0.4 },
      { node: root.querySelector('#why-centre-grass-1'), x: 1110, y: 775, base: 6, amp: 6, gust: 24, p: 1.1 },
      { node: root.querySelector('#why-centre-grass-2'), x: 1248, y: 775, base: 6, amp: 6, gust: 22, p: 1.9 },
      { node: root.querySelector('#why-centre-grass-3'), x: 1426, y: 775, base: 7, amp: 5, gust: 24, p: 2.7 },
      { node: root.querySelector('#why-centre-grass-4'), x: 1816, y: 775, base: 8, amp: 6, gust: 26, p: 3.4 },
    ];

    const wakePaths = [
      root.querySelector('#why-centre-sw-0'),
      root.querySelector('#why-centre-sw-1'),
      root.querySelector('#why-centre-sw-2'),
    ];

    this._state = {
      step: 1,
      calmRibbons,
      gustRibbons,
      gustGroup: root.querySelector('#why-centre-ribbons-gust'),
      sprayBurst: root.querySelector('#why-centre-spray-burst'),
      sockBands,
      sockTail: root.querySelector('#why-centre-sock-tail'),
      sockThroat: root.querySelector('#why-centre-sock-throat'),
      swivel: root.querySelector('#why-centre-swivel'),
      wakePaths,
      palms: palmCfg,
      grass: grassCfg,
      clouds: [
        { node: root.querySelector('#why-centre-cloud-1'), speed: 3.2, span: 120, off: 0 },
        { node: root.querySelector('#why-centre-cloud-2'), speed: 4.5, span: 140, off: 30 },
        { node: root.querySelector('#why-centre-cloud-3'), speed: 2.6, span: 100, off: 60 },
        { node: root.querySelector('#why-centre-cloud-4'), speed: 3.8, span: 120, off: 15 },
      ],
      seaFar: root.querySelector('#why-centre-sea-far'),
      seaMid1: root.querySelector('#why-centre-sea-mid1'),
      seaMid2: root.querySelector('#why-centre-sea-mid2'),
      seaFront: root.querySelector('#why-centre-sea-front'),
      crests: [
        { node: root.querySelector('#why-centre-crest-1'), x: 186, y: 752 },
        { node: root.querySelector('#why-centre-crest-2'), x: 508, y: 752 },
        { node: root.querySelector('#why-centre-crest-3'), x: 832, y: 752 },
        { node: root.querySelector('#why-centre-crest-4'), x: 295, y: 779 },
        { node: root.querySelector('#why-centre-crest-5'), x: 649, y: 779 },
        { node: root.querySelector('#why-centre-crest-6'), x: 921, y: 778 },
      ],
      clockSweepGroup: root.querySelector('#why-centre-clock-sweep'),
      clockSector: root.querySelector('#why-centre-clock-sector'),
      clockArc: root.querySelector('#why-centre-clock-arc'),
      clockHand: root.querySelector('#why-centre-clock-hand'),
      lastGustVis: null,
      lastClockVis: null,
      lastSprayVis: null,
    };
  },

  step(n, api) {
    if (!this._state) return;
    this._state.step = Math.max(1, Math.min(3, n));
  },

  _updateSock(st, t, localGust) {
    const mx = 1434;
    const my = 304;
    const baseLen = 348 + 20 * localGust;
    const baseAngle = 0.30 - 0.35 * localGust;
    const droopCurve = 0.14 * (1 - 0.72 * localGust);
    const waveFreq = 5.4 + 4.8 * localGust;
    const waveAmp = 5.5 + 15.5 * localGust;
    const breath = 1 + (0.04 + 0.06 * localGust) * Math.sin(t * 7.2);

    const ptsTop = [];
    const ptsBot = [];
    const ptsMid = [];
    const ptsMidShade = [];

    for (let i = 0; i <= 5; i++) {
      const s = i / 5;
      const dist = s * baseLen;
      const localAngle = baseAngle + droopCurve * s * s;
      const flutter = waveAmp * (0.08 + 0.92 * Math.pow(s, 1.3)) * Math.sin(waveFreq * t - 5.2 * s);
      const cx = mx + dist * Math.cos(localAngle);
      const cy = my + dist * Math.sin(localAngle) + flutter;
      const rad = (37 - 19 * s) * (s === 0 ? 1 : breath * (0.94 + 0.08 * localGust));
      const nx = -Math.sin(localAngle);
      const ny = Math.cos(localAngle);
      const tx = cx + nx * -rad;
      const ty = cy + ny * -rad;
      const bx = cx + nx * rad;
      const by = cy + ny * rad;
      const sx = cx + nx * (rad * 0.42);
      const sy = cy + ny * (rad * 0.42);
      ptsTop.push([tx, ty]);
      ptsBot.push([bx, by]);
      ptsMid.push([cx, cy]);
      ptsMidShade.push([sx, sy]);
    }

    for (let i = 0; i < 5; i++) {
      const b = st.sockBands[i];
      if (!b.main) continue;
      const t0 = ptsTop[i], t1 = ptsTop[i + 1];
      const b1 = ptsBot[i + 1], b0 = ptsBot[i];
      const s0 = ptsMidShade[i], s1 = ptsMidShade[i + 1];
      b.main.setAttribute(
        'points',
        `${t0[0].toFixed(1)},${t0[1].toFixed(1)} ${t1[0].toFixed(1)},${t1[1].toFixed(1)} ${b1[0].toFixed(1)},${b1[1].toFixed(1)} ${b0[0].toFixed(1)},${b0[1].toFixed(1)}`
      );
      if (b.shade) {
        b.shade.setAttribute(
          'points',
          `${s0[0].toFixed(1)},${s0[1].toFixed(1)} ${s1[0].toFixed(1)},${s1[1].toFixed(1)} ${b1[0].toFixed(1)},${b1[1].toFixed(1)} ${b0[0].toFixed(1)},${b0[1].toFixed(1)}`
        );
      }
    }

    const tailCenter = ptsMid[5];
    const tailTop = ptsTop[5];
    const tailBot = ptsBot[5];
    const tailR = Math.hypot(tailBot[0] - tailTop[0], tailBot[1] - tailTop[1]) * 0.5;
    if (st.sockTail) {
      st.sockTail.setAttribute('cx', tailCenter[0].toFixed(1));
      st.sockTail.setAttribute('cy', tailCenter[1].toFixed(1));
      st.sockTail.setAttribute('ry', tailR.toFixed(1));
      st.sockTail.setAttribute('rx', (5.5 + 3 * localGust).toFixed(1));
    }

    const wakeReach = 54 + 52 * localGust;
    for (let i = 0; i < st.wakePaths.length; i++) {
      const wp = st.wakePaths[i];
      if (!wp) continue;
      const offY = (i - 1) * 14;
      const wx = tailCenter[0] + 8;
      const wy = tailCenter[1] + offY;
      const wobble = 7 * Math.sin(t * (4.8 + 3.2 * localGust) + i * 2.1);
      const ex = Math.min(1914, wx + wakeReach);
      wp.setAttribute(
        'd',
        `M${wx.toFixed(1)} ${wy.toFixed(1)} C${(wx + wakeReach * 0.35).toFixed(1)} ${(wy + wobble).toFixed(1)} ${(wx + wakeReach * 0.68).toFixed(1)} ${(wy - wobble).toFixed(1)} ${ex.toFixed(1)} ${(wy + wobble * 0.3).toFixed(1)}`
      );
      wp.setAttribute('opacity', (0.42 + 0.45 * localGust).toFixed(2));
    }
  },

  _updatePalms(st, t, frontX, gustEnable) {
    for (let i = 0; i < st.palms.length; i++) {
      const p = st.palms[i];
      const g = this._gustAtX(p.bx, frontX, gustEnable);
      const sway = Math.sin(t * 1.45 + p.phase) * 4.5 + Math.sin(t * 3.1 + p.phase * 1.7) * 2.0;
      const lean = p.baseLean + p.gustLean * g + sway * (1 + g * 0.8);
      const cx = p.bx + lean;
      const cy = p.by - p.h + lean * lean * 0.0028;
      const midX = p.bx + lean * 0.28;
      const midY = p.by - p.h * 0.56;
      const d = `M${p.bx} ${p.by} Q${midX.toFixed(1)} ${midY.toFixed(1)} ${cx.toFixed(1)} ${cy.toFixed(1)}`;
      if (p.trunk) p.trunk.setAttribute('d', d);
      if (p.outline) p.outline.setAttribute('d', d);

      const bark = p.barkLines;
      for (let s = 0; s < bark.length; s++) {
        const u = (s + 1) / p.segs;
        const inv = 1 - u;
        const bx = inv * inv * p.bx + 2 * inv * u * midX + u * u * cx;
        const by = inv * inv * p.by + 2 * inv * u * midY + u * u * cy;
        const hw = (p.w * 0.44) * (1 - 0.16 * u);
        bark[s].setAttribute('x1', (bx - hw).toFixed(1));
        bark[s].setAttribute('y1', (by + 1.5).toFixed(1));
        bark[s].setAttribute('x2', (bx + hw).toFixed(1));
        bark[s].setAttribute('y2', (by - 1.5).toFixed(1));
      }

      if (p.crown) {
        const crownRot = 4 + g * 14 + Math.sin(t * (2.6 + g * 3.4) + p.phase) * (2.8 + g * 5.2);
        p.crown.setAttribute('transform', `translate(${cx.toFixed(1)} ${cy.toFixed(1)}) rotate(${crownRot.toFixed(2)})`);
      }
      if (p.fBack) {
        const rBack = Math.sin(t * (3.4 + g * 4.2) + p.phase + 0.9) * (3 + g * 6);
        p.fBack.setAttribute('transform', `rotate(${rBack.toFixed(2)})`);
      }
      if (p.fFront) {
        const rFront = Math.sin(t * (4.1 + g * 5.0) + p.phase) * (3.5 + g * 7.5);
        p.fFront.setAttribute('transform', `rotate(${rFront.toFixed(2)})`);
      }
    }
  },

  draw(api, t, dt) {
    const st = this._state;
    if (!st) return;

    const step = st.step;
    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    // Gentle cloud drift (quiet continuous movement)
    for (let i = 0; i < st.clouds.length; i++) {
      const c = st.clouds[i];
      if (!c.node) continue;
      const dx = Math.sin((t * c.speed + c.off) * 0.045) * 18;
      c.node.setAttribute('transform', `translate(${dx.toFixed(1)} 0)`);
    }

    // Gust cycle strictly a function of t so transitions 2 -> 3 never jump
    const gustPeriod = 4.2;
    const gustSweep = 2.65;
    const gustPhase = t % gustPeriod;
    const gustFrontX = gustPhase <= gustSweep
      ? -240 + (gustPhase / gustSweep) * 2380
      : 2200;

    let gustEnable = 0;
    if (step === 2) {
      gustEnable = this._smoothstep(0, 0.4, stepElapsed);
    } else if (step >= 3) {
      gustEnable = 1;
    }

    // Calm wind ribbons stream continuously left to right
    for (let i = 0; i < st.calmRibbons.length; i++) {
      const r = st.calmRibbons[i];
      const p = ((t * r.speed) / r.len + r.phase) % 1;
      const offset = -p * r.len;
      const fadeIn = this._smoothstep(0, 0.14, p);
      const fadeOut = 1 - this._smoothstep(0.84, 1.0, p);
      r.node.setAttribute('stroke-dashoffset', offset.toFixed(1));
      r.node.setAttribute('opacity', (0.78 * fadeIn * fadeOut).toFixed(2));
    }

    // Gust ribbons (Step 2+ ONLY)
    const showGust = step >= 2 && gustEnable > 0.01 && gustPhase <= gustSweep + 0.25;
    if (showGust !== st.lastGustVis) {
      st.gustGroup.setAttribute('visibility', showGust ? 'visible' : 'hidden');
      st.lastGustVis = showGust;
    }
    if (showGust) {
      const baseFrac = gustPhase / gustSweep;
      for (let i = 0; i < st.gustRibbons.length; i++) {
        const gr = st.gustRibbons[i];
        const f = Math.max(0, Math.min(1.08, baseFrac - gr.delay));
        const offset = gr.seg - f * (gr.len + gr.seg);
        const fade = this._smoothstep(0, 0.12, f) * (1 - this._smoothstep(0.88, 1.05, f)) * gustEnable;
        gr.node.setAttribute('stroke-dashoffset', offset.toFixed(1));
        gr.node.setAttribute('opacity', (0.9 * fade).toFixed(2));
      }
    }

    // Sea waves (quiet continuous roll + slight gust chop)
    const seaGust = this._gustAtX(520, gustFrontX, gustEnable);
    if (st.seaFar) {
      const sx = -((t * 14) % 120);
      const sy = Math.sin(t * 0.9) * 1.8;
      st.seaFar.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }
    if (st.seaMid1) {
      const sx = -((t * 22) % 110);
      const sy = Math.sin(t * 1.25 + 1.1) * (2.2 + seaGust * 2.5);
      st.seaMid1.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }
    if (st.seaMid2) {
      const sx = -((t * 32) % 120);
      const sy = Math.sin(t * 1.55 + 2.2) * (2.8 + seaGust * 3.5);
      st.seaMid2.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }
    if (st.seaFront) {
      const sx = -((t * 42) % 140);
      const sy = Math.sin(t * 1.85 + 0.5) * (3.2 + seaGust * 3.0);
      st.seaFront.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }

    for (let i = 0; i < st.crests.length; i++) {
      const c = st.crests[i];
      if (!c.node) continue;
      const g = this._gustAtX(c.x, gustFrontX, gustEnable);
      const op = 0.55 + 0.45 * g + 0.1 * Math.sin(t * 2.1 + i);
      c.node.setAttribute('opacity', Math.min(1, Math.max(0.25, op)).toFixed(2));
    }

    // Coastal spray burst against seawall when gust hits shoreline
    const surfGust = this._gustAtX(985, gustFrontX, gustEnable);
    const showSpray = step >= 2 && surfGust > 0.22;
    if (showSpray !== st.lastSprayVis) {
      st.sprayBurst.setAttribute('visibility', showSpray ? 'visible' : 'hidden');
      st.lastSprayVis = showSpray;
    }
    if (showSpray) {
      const scale = 0.72 + surfGust * 0.48;
      st.sprayBurst.setAttribute('transform', `translate(985 780) scale(${scale.toFixed(2)}) translate(-985 -780)`);
      st.sprayBurst.setAttribute('opacity', Math.min(1, surfGust * 1.25).toFixed(2));
    }

    // Palms bend & whip sequentially as gust crosses each x coordinate
    this._updatePalms(st, t, gustFrontX, gustEnable);

    // Coastal dune grass flattens in gusts
    for (let i = 0; i < st.grass.length; i++) {
      const gr = st.grass[i];
      if (!gr.node) continue;
      const g = this._gustAtX(gr.x, gustFrontX, gustEnable);
      const skew = -(gr.base + gr.gust * g + Math.sin(t * (2.5 + g * 3.8) + gr.p) * gr.amp);
      gr.node.setAttribute('transform', `translate(${gr.x} ${gr.y}) skewX(${skew.toFixed(1)})`);
    }

    // Hero windsock flutters strongly when gust arrives at x = 1434
    const sockGust = this._gustAtX(1434, gustFrontX, gustEnable);
    this._updateSock(st, t, sockGust);

    // Fixed "64 knots" board deliberately untouched — zero motion

    // Schematic 1-minute clock hand & filled sector (Step 3 ONLY)
    const clockActive = step >= 3;
    if (clockActive !== st.lastClockVis) {
      st.clockSweepGroup.setAttribute('visibility', clockActive ? 'visible' : 'hidden');
      st.lastClockVis = clockActive;
    }
    if (clockActive) {
      const cycle = 12.8;
      const sweepDur = 12.0;
      const raw = stepElapsed % cycle;
      const frac = raw <= sweepDur ? raw / sweepDur : 1;
      const fade = raw <= sweepDur ? 1 : 1 - this._smoothstep(sweepDur, cycle, raw);
      const deg = frac * 360;
      st.clockHand.setAttribute('transform', `translate(1152 480) rotate(${deg.toFixed(2)})`);
      st.clockSector.setAttribute('d', this._describeSector(1152, 480, 88, frac));
      st.clockArc.setAttribute('d', this._describeArc(1152, 480, 86, frac));
      st.clockSweepGroup.setAttribute('opacity', fade.toFixed(2));
    } else {
      st.clockHand.setAttribute('transform', 'translate(1152 480) rotate(0)');
    }
  },

  dispose() {
    this._state = null;
  },
});
