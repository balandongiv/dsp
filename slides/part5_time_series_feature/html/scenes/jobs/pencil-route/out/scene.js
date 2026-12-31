Scene.register('pencil-route', {
  setup(api) {
    const root = api.slide;
    const $ = (sel) => root.querySelector(sel);

    const ROUTE_PTS = [
      { x: 220,  y: 648 }, // 0: start P1
      { x: 410,  y: 648 }, // 1: end P1 / bottom M1
      { x: 410,  y: 576 }, // 2: top M1 / start P2
      { x: 610,  y: 576 }, // 3: end P2 / top M2 (Turn 1)
      { x: 610,  y: 734 }, // 4: bottom M2 / start P3
      { x: 810,  y: 734 }, // 5: end P3 / bottom M3 (Turn 2)
      { x: 810,  y: 488 }, // 6: top M3 / start P4 (Long move!)
      { x: 1156, y: 488 }, // 7: end P4 / top M4 (Turn 3)
      { x: 1156, y: 612 }, // 8: bottom M4 / start P5
      { x: 1366, y: 612 }, // 9: end P5
    ];

    const SEGS = [];
    let totalLen = 0;
    for (let i = 0; i < ROUTE_PTS.length - 1; i++) {
      const a = ROUTE_PTS[i];
      const b = ROUTE_PTS[i + 1];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      SEGS.push({ ax: a.x, ay: a.y, bx: b.x, by: b.y, len, s0: totalLen, s1: totalLen + len });
      totalLen += len;
    }

    const SPEED = 360; // px per second steady tracing pace
    const TRACE_DUR = totalLen / SPEED; // ~4.85s
    const SLIDE_DUR = 1.35; // Sheet transition duration in step 2

    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const easeOutCubic = (u) => 1 - Math.pow(1 - clamp(u, 0, 1), 3);
    const easeInOutCubic = (u) => {
      u = clamp(u, 0, 1);
      return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    };

    function sampleRoute(s) {
      s = clamp(s, 0, totalLen);
      for (let i = 0; i < SEGS.length; i++) {
        const seg = SEGS[i];
        if (s <= seg.s1 || i === SEGS.length - 1) {
          const u = seg.len > 0 ? clamp((s - seg.s0) / seg.len, 0, 1) : 0;
          return {
            x: seg.ax + (seg.bx - seg.ax) * u,
            y: seg.ay + (seg.by - seg.ay) * u,
            segIndex: i,
            u,
          };
        }
      }
      return { x: 1366, y: 612, segIndex: SEGS.length - 1, u: 1 };
    }

    // Build crisp ruler tick marks once in setup (no numbers!)
    const ticksGroup = $('#pencil-route-ruler-ticks');
    if (ticksGroup && ticksGroup.children.length === 0) {
      const svgNS = 'http://www.w3.org/2000/svg';
      let dMajor = '';
      let dMinor = '';
      for (let i = 0; i <= 58; i++) {
        const x = 166 + i * 10.2;
        if (x > 760) break;
        if (i % 5 === 0) {
          dMajor += `M ${x.toFixed(1)} 836 V 818 `;
        } else if (i % 2 === 0) {
          dMinor += `M ${x.toFixed(1)} 836 V 825 `;
        } else {
          dMinor += `M ${x.toFixed(1)} 836 V 829 `;
        }
      }
      const pMinor = document.createElementNS(svgNS, 'path');
      pMinor.setAttribute('d', dMinor);
      pMinor.setAttribute('stroke', 'var(--sk-blue-line)');
      pMinor.setAttribute('stroke-width', '1.8');
      pMinor.setAttribute('stroke-linecap', 'round');
      ticksGroup.appendChild(pMinor);

      const pMajor = document.createElementNS(svgNS, 'path');
      pMajor.setAttribute('d', dMajor);
      pMajor.setAttribute('stroke', 'var(--sk-navy)');
      pMajor.setAttribute('stroke-width', '2.5');
      pMajor.setAttribute('stroke-linecap', 'round');
      ticksGroup.appendChild(pMajor);
    }

    const els = {
      sheetA: $('#pencil-route-sheet-a'),
      sheetB: $('#pencil-route-sheet-b'),
      traceA: $('#pencil-route-trace-a'),
      traceB: $('#pencil-route-trace-b'),
      m3Amber: $('#pencil-route-m3-amber'),
      longStrip: $('#pencil-route-long-strip'),
      longMoveLbl: $('#pencil-route-long-move'),
      lblRouteA: $('#pencil-route-lbl-route-a'),
      lblTurnsA: $('#pencil-route-lbl-turns-a'),
      lblRouteB: $('#pencil-route-lbl-route-b'),
      lblTurnsB: $('#pencil-route-lbl-turns-b'),
      beadA: $('#pencil-route-bead-a'),
      beadB: $('#pencil-route-bead-b'),
      pencil: $('#pencil-route-pencil'),
      pencilShadow: $('#pencil-route-pencil-shadow'),
      nibRing: $('#pencil-route-nib-ring'),
      brushes: [
        { el: $('#pencil-route-brush-1'), cx: 64, cy: 592, base: -14, amp: 1.4, freq: 0.37, phase: 0.0 },
        { el: $('#pencil-route-brush-2'), cx: 88, cy: 590, base: -3,  amp: 1.1, freq: 0.29, phase: 1.7 },
        { el: $('#pencil-route-brush-3'), cx: 111, cy: 592, base: 8,  amp: 1.5, freq: 0.43, phase: 3.1 },
        { el: $('#pencil-route-brush-4'), cx: 132, cy: 596, base: 20, amp: 0.8, freq: 0.23, phase: 4.5 },
      ],
      brkA: [
        { g: $('#pencil-route-brk-a1'), spine: $('#pencil-route-brk-a1-spine'), head: $('#pencil-route-brk-a1-head'), pulse: $('#pencil-route-brk-a1-pulse'), x: 380, y0: 648, y1: 576, s0: SEGS[1].s0, s1: SEGS[1].s1, phase: 0.0, rate: 82 },
        { g: $('#pencil-route-brk-a2'), spine: $('#pencil-route-brk-a2-spine'), head: $('#pencil-route-brk-a2-head'), pulse: $('#pencil-route-brk-a2-pulse'), x: 648, y0: 576, y1: 734, s0: SEGS[3].s0, s1: SEGS[3].s1, phase: 1.9, rate: 82 },
        { g: $('#pencil-route-brk-a3'), spine: $('#pencil-route-brk-a3-spine'), head: $('#pencil-route-brk-a3-head'), pulse: $('#pencil-route-brk-a3-pulse'), x: 848, y0: 734, y1: 488, s0: SEGS[5].s0, s1: SEGS[5].s1, phase: 3.4, rate: 82 },
        { g: $('#pencil-route-brk-a4'), spine: $('#pencil-route-brk-a4-spine'), head: $('#pencil-route-brk-a4-head'), pulse: $('#pencil-route-brk-a4-pulse'), x: 1194, y0: 488, y1: 612, s0: SEGS[7].s0, s1: SEGS[7].s1, phase: 5.0, rate: 82 },
      ],
      brkB: [
        { g: $('#pencil-route-brk-b1'), spine: $('#pencil-route-brk-b1-spine'), head: $('#pencil-route-brk-b1-head'), pulse: $('#pencil-route-brk-b1-pulse'), x: 380, y0: 648, y1: 576, s0: SEGS[1].s0, s1: SEGS[1].s1, phase: 0.0, rate: 82 },
        { g: $('#pencil-route-brk-b2'), spine: $('#pencil-route-brk-b2-spine'), head: $('#pencil-route-brk-b2-head'), pulse: $('#pencil-route-brk-b2-pulse'), x: 648, y0: 576, y1: 734, s0: SEGS[3].s0, s1: SEGS[3].s1, phase: 1.9, rate: 82 },
        { g: $('#pencil-route-brk-b3'), spine: $('#pencil-route-brk-b3-spine'), head: $('#pencil-route-brk-b3-head'), pulse: $('#pencil-route-brk-b3-pulse'), x: 848, y0: 734, y1: 488, s0: SEGS[5].s0, s1: SEGS[5].s1, phase: 3.4, rate: 82 },
        { g: $('#pencil-route-brk-b4'), spine: $('#pencil-route-brk-b4-spine'), head: $('#pencil-route-brk-b4-head'), pulse: $('#pencil-route-brk-b4-pulse'), x: 1194, y0: 488, y1: 612, s0: SEGS[7].s0, s1: SEGS[7].s1, phase: 5.0, rate: 82 },
      ],
      turnsA: [
        { g: $('#pencil-route-turn-a1'), arc: $('#pencil-route-turn-a1-arc'), cx: 610, cy: 576, trigger: SEGS[3].s0, phase: 0.0 },
        { g: $('#pencil-route-turn-a2'), arc: $('#pencil-route-turn-a2-arc'), cx: 810, cy: 734, trigger: SEGS[5].s0, phase: 2.1 },
        { g: $('#pencil-route-turn-a3'), arc: $('#pencil-route-turn-a3-arc'), cx: 1156, cy: 488, trigger: SEGS[7].s0, phase: 4.2 },
      ],
      turnsB: [
        { g: $('#pencil-route-turn-b1'), arc: $('#pencil-route-turn-b1-arc'), cx: 610, cy: 576, trigger: SEGS[3].s0, phase: 0.0 },
        { g: $('#pencil-route-turn-b2'), arc: $('#pencil-route-turn-b2-arc'), cx: 810, cy: 734, trigger: SEGS[5].s0, phase: 2.1 },
        { g: $('#pencil-route-turn-b3'), arc: $('#pencil-route-turn-b3-arc'), cx: 1156, cy: 488, trigger: SEGS[7].s0, phase: 4.2 },
      ],
    };

    // Angle chosen purely from tip y so the 420 px pencil stays inside paper margins and clears ruler & labels
    function pencilAngleForY(y, breathDeg) {
      const u = clamp((734 - y) / (734 - 488), 0, 1);
      return 8 + u * 16 + breathDeg;
    }

    function setBracket(b, curS, t, isAmbient) {
      const p = clamp((curS - b.s0) / (b.s1 - b.s0), 0, 1);
      if (p <= 0) {
        b.g.setAttribute('opacity', '0');
        return;
      }
      b.g.setAttribute('opacity', String(Math.min(1, p * 5).toFixed(3)));
      const yCur = b.y0 + (b.y1 - b.y0) * p;
      b.spine.setAttribute('y2', yCur.toFixed(1));
      b.head.setAttribute('transform', `translate(${b.x} ${yCur.toFixed(1)})`);

      if (isAmbient && p >= 1) {
        const span = Math.abs(b.y1 - b.y0);
        const cycle = (span / b.rate) + 0.9; // Longer vertical move takes noticeably longer pulse travel!
        const raw = ((t + b.phase) % cycle + cycle) % cycle;
        const frac = raw / (span / b.rate);
        if (frac >= 0 && frac <= 1) {
          const py = b.y0 + (b.y1 - b.y0) * frac;
          const fade = Math.sin(frac * Math.PI);
          b.pulse.setAttribute('cy', py.toFixed(1));
          b.pulse.setAttribute('opacity', (fade * 0.95).toFixed(3));
        } else {
          b.pulse.setAttribute('opacity', '0');
        }
      } else {
        b.pulse.setAttribute('opacity', '0');
      }
    }

    function setTurn(tn, curS, t) {
      if (curS < tn.trigger - 8) {
        tn.g.setAttribute('opacity', '0');
        return;
      }
      const p = easeOutCubic((curS - (tn.trigger - 8)) / 95);
      const scale = 0.65 + 0.35 * p + 0.035 * Math.sin(t * 2.1 + tn.phase) * p;
      const swing = Math.sin(t * 1.45 + tn.phase) * 14 * p;
      tn.g.setAttribute('opacity', p.toFixed(3));
      tn.g.setAttribute('transform', `translate(${tn.cx} ${tn.cy}) scale(${scale.toFixed(3)})`);
      tn.arc.setAttribute('transform', `rotate(${swing.toFixed(2)})`);
    }

    // An unseen label is held at its place on the table while its sheet slides by `shift`
    function showLabel(el, op, shift = 0) {
      el.setAttribute('opacity', op.toFixed(3));
      el.setAttribute('transform', `translate(${op > 0.001 ? 0 : (-shift).toFixed(1)} 0)`);
    }

    function setSheetLabels(lblRoute, lblTurns, curS) {
      const pRoute = easeOutCubic((curS - 110) / 80);
      showLabel(lblRoute, pRoute);
      const pTurns = easeOutCubic((curS - (SEGS[3].s0 - 8)) / 100);
      showLabel(lblTurns, pTurns);
    }

    function updateTravelBead(el, t, traceDone, isStep2) {
      if (!traceDone) {
        el.setAttribute('opacity', '0');
        return;
      }
      const lapSpeed = 215;
      const pauseLen = 170;
      const dist = ((t * lapSpeed) % (totalLen + pauseLen) + (totalLen + pauseLen)) % (totalLen + pauseLen);
      if (dist > totalLen) {
        el.setAttribute('opacity', '0');
        return;
      }
      const pt = sampleRoute(dist);
      const edgeFade = Math.min(clamp(dist / 65, 0, 1), clamp((totalLen - dist) / 65, 0, 1));
      const onLongMove = isStep2 && pt.segIndex === 5;
      el.setAttribute('cx', pt.x.toFixed(1));
      el.setAttribute('cy', pt.y.toFixed(1));
      el.setAttribute('r', onLongMove ? '9.5' : '7.5');
      el.setAttribute('fill', onLongMove ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      el.setAttribute('opacity', (edgeFade * 0.95).toFixed(3));
    }

    function applyPencil(x, y, ang, lift, drawActive, t) {
      const shadowX = x + 4 + lift * 0.25;
      const shadowY = y + 11 + lift * 0.32;
      const shadowOp = clamp(0.22 - lift * 0.004, 0.08, 0.24);
      const shadowScale = 1 + lift * 0.003;

      els.pencil.setAttribute('transform', `translate(${x.toFixed(1)} ${(y - lift).toFixed(1)}) rotate(${ang.toFixed(2)})`);
      els.pencilShadow.setAttribute(
        'transform',
        `translate(${shadowX.toFixed(1)} ${shadowY.toFixed(1)}) rotate(${ang.toFixed(2)}) scale(${shadowScale.toFixed(3)})`
      );
      els.pencilShadow.setAttribute('opacity', shadowOp.toFixed(3));

      if (drawActive) {
        const pulse = 0.5 + 0.5 * Math.sin(t * 14);
        els.nibRing.setAttribute('r', (6 + pulse * 4).toFixed(1));
        els.nibRing.setAttribute('opacity', (0.35 + pulse * 0.35).toFixed(3));
      } else {
        els.nibRing.setAttribute('opacity', '0');
      }
    }

    function updateSheetA(s, t, showAmbient) {
      els.traceA.setAttribute('stroke-dashoffset', (totalLen - s).toFixed(1));
      for (let i = 0; i < els.brkA.length; i++) setBracket(els.brkA[i], s, t, showAmbient);
      for (let i = 0; i < els.turnsA.length; i++) setTurn(els.turnsA[i], s, t);
      setSheetLabels(els.lblRouteA, els.lblTurnsA, s);
      updateTravelBead(els.beadA, t, showAmbient && s >= totalLen, false);
    }

    function updateSheetB(s, t, showAmbient) {
      els.traceB.setAttribute('stroke-dashoffset', (totalLen - s).toFixed(1));
      for (let i = 0; i < els.brkB.length; i++) setBracket(els.brkB[i], s, t, showAmbient);
      for (let i = 0; i < els.turnsB.length; i++) setTurn(els.turnsB[i], s, t);
      setSheetLabels(els.lblRouteB, els.lblTurnsB, s);

      // Move 3 amber highlight strip & amber segment grow with the pencil climb
      const m3p = clamp((s - SEGS[5].s0) / SEGS[5].len, 0, 1);
      if (m3p > 0) {
        const h = m3p * SEGS[5].len;
        els.m3Amber.setAttribute('opacity', '1');
        els.m3Amber.setAttribute('stroke-dashoffset', (SEGS[5].len - h).toFixed(1));
        els.longStrip.setAttribute('opacity', (0.72 + 0.14 * Math.sin(t * 2.3)).toFixed(3));
        els.longStrip.setAttribute('y', (734 - h).toFixed(1));
        els.longStrip.setAttribute('height', h.toFixed(1));
      } else {
        els.m3Amber.setAttribute('opacity', '0');
        els.m3Amber.setAttribute('stroke-dashoffset', SEGS[5].len.toFixed(1));
        els.longStrip.setAttribute('opacity', '0');
        els.longStrip.setAttribute('height', '0');
      }

      // Reveal 'Long move' plate right as the tip reaches top of Move 3 (y=488), clearing the pencil shaft cleanly
      const lblP = easeOutCubic((s - SEGS[5].s1 + 2) / 90);
      showLabel(els.longMoveLbl, lblP);

      updateTravelBead(els.beadB, t, showAmbient && s >= totalLen, true);
    }

    this._state = {
      step: 1,
      fallbackStepStart: 0,
      lastT: 0,
      els,
      SPEED,
      TRACE_DUR,
      SLIDE_DUR,
      totalLen,
      sampleRoute,
      easeInOutCubic,
      pencilAngleForY,
      applyPencil,
      updateSheetA,
      showLabel,
      updateSheetB,
    };
  },

  step(n, api) {
    if (!this._state) return;
    const target = n >= 2 ? 2 : 1;
    this._state.step = target;
    this._state.fallbackStepStart = this._state.lastT;
  },

  draw(api, t) {
    const st = this._state;
    if (!st) return;
    st.lastT = t;

    const currentStep = api && typeof api.step === 'number' && api.step >= 2 ? 2 : st.step;
    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : st.fallbackStepStart;
    const elapsed = Math.max(0, t - stepStarted);
    const { els } = st;

    // Quiet ambient sway on cup brushes (independent prime-ratio periods, always running)
    for (let i = 0; i < els.brushes.length; i++) {
      const br = els.brushes[i];
      if (!br.el) continue;
      const sway = br.base + Math.sin(t * br.freq * Math.PI * 2 + br.phase) * br.amp;
      br.el.setAttribute('transform', `translate(${br.cx} ${br.cy}) rotate(${sway.toFixed(2)})`);
    }

    if (currentStep < 2) {
      // STEP 1: Pure blue brackets + Turn rings + Route, NO amber Long move anywhere
      els.sheetA.setAttribute('transform', 'translate(0 0)');
      els.sheetA.setAttribute('display', 'inline');
      els.sheetB.setAttribute('display', 'none');
      els.sheetB.setAttribute('transform', 'translate(1920 0)');

      const s = Math.min(st.totalLen, elapsed * st.SPEED);
      const isDrawing = elapsed < st.TRACE_DUR;
      st.updateSheetA(s, t, !isDrawing);

      const pt = st.sampleRoute(s);
      const breath = isDrawing ? Math.sin(t * 9) * 0.45 : Math.sin(t * 1.4) * 1.65;
      const ang = st.pencilAngleForY(pt.y, breath);
      st.applyPencil(pt.x, pt.y, ang, 0, isDrawing, t);
    } else {
      // STEP 2: Smooth paper advance from Sheet A to Sheet B, retrace, reveal amber Long move on Move 3
      els.sheetB.setAttribute('display', 'inline');

      if (elapsed < st.SLIDE_DUR) {
        const u = elapsed / st.SLIDE_DUR;
        const e = st.easeInOutCubic(u);
        const shiftX = -1920 * e;

        els.sheetA.setAttribute('display', 'inline');
        els.sheetA.setAttribute('transform', `translate(${shiftX.toFixed(1)} 0)`);
        els.sheetB.setAttribute('transform', `translate(${(shiftX + 1920).toFixed(1)} 0)`);

        st.updateSheetA(st.totalLen, t, false);
        // The old sheet's labels fade before the paper carries them out
        const fade = Math.max(0, 1 - u * 4);
        st.showLabel(st.els.lblRouteA, fade, shiftX);
        st.showLabel(st.els.lblTurnsA, fade, shiftX);
        st.updateSheetB(0, t, false);
        for (const el of [st.els.lblRouteB, st.els.lblTurnsB, st.els.longMoveLbl]) st.showLabel(el, 0, shiftX + 1920);

        // Pencil lifts cleanly off the endpoint and glides smoothly back to start as the fresh sheet glides in
        const px = 1366 + (220 - 1366) * e;
        const py = 612 + (648 - 612) * e;
        const lift = Math.sin(u * Math.PI) * 28;
        const ang = st.pencilAngleForY(py, Math.sin(u * Math.PI) * 4);
        st.applyPencil(px, py, ang, lift, false, t);
      } else {
        els.sheetA.setAttribute('display', 'none');
        els.sheetB.setAttribute('transform', 'translate(0 0)');

        const traceElapsed = elapsed - st.SLIDE_DUR;
        const s = Math.min(st.totalLen, traceElapsed * st.SPEED);
        const isDrawing = traceElapsed < st.TRACE_DUR;
        st.updateSheetB(s, t, !isDrawing);

        const pt = st.sampleRoute(s);
        const breath = isDrawing ? Math.sin(t * 9) * 0.45 : Math.sin(t * 1.35) * 1.65;
        const ang = st.pencilAngleForY(pt.y, breath);
        st.applyPencil(pt.x, pt.y, ang, 0, isDrawing, t);
      }
    }
  },

  dispose() {
    this._state = null;
  },
});
