Scene.register('stamp-on-stack', {
  _state: null,

  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const qs = (id) => root.querySelector('#stamp-on-stack-' + id);

    function el(tag, attrs, parent) {
      const node = document.createElementNS(svgNS, tag);
      if (attrs) {
        for (const k in attrs) node.setAttribute(k, String(attrs[k]));
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    function buildGearPath(teeth, mod) {
      const rp = (teeth * mod) / 2;
      const ra = rp + mod * 0.85;
      const rd = rp - mod * 1.05;
      const step = (Math.PI * 2) / teeth;
      let d = '';
      for (let i = 0; i < teeth; i++) {
        const a0 = i * step;
        const a1 = a0 - step * 0.24;
        const a2 = a0 - step * 0.13;
        const a3 = a0 + step * 0.13;
        const a4 = a0 + step * 0.24;
        const p1x = (Math.cos(a1) * rd).toFixed(2);
        const p1y = (Math.sin(a1) * rd).toFixed(2);
        const p2x = (Math.cos(a2) * ra).toFixed(2);
        const p2y = (Math.sin(a2) * ra).toFixed(2);
        const p3x = (Math.cos(a3) * ra).toFixed(2);
        const p3y = (Math.sin(a3) * ra).toFixed(2);
        const p4x = (Math.cos(a4) * rd).toFixed(2);
        const p4y = (Math.sin(a4) * rd).toFixed(2);
        d += (i === 0 ? `M${p1x} ${p1y}` : ` L${p1x} ${p1y}`) +
             ` L${p2x} ${p2y} L${p3x} ${p3y} L${p4x} ${p4y}`;
      }
      return d + ' Z';
    }

    function addGear(parent, cx, cy, teeth, mod, fill, spokes) {
      const g = el('g', { transform: `translate(${cx} ${cy})` }, parent);
      el('path', {
        d: buildGearPath(teeth, mod),
        fill,
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.6',
        'stroke-linejoin': 'round',
      }, g);
      const rp = (teeth * mod) / 2;
      el('circle', {
        r: (rp - mod * 1.45).toFixed(1),
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2',
      }, g);
      for (let s = 0; s < spokes; s++) {
        const ang = (s / spokes) * Math.PI * 2;
        const rIn = 6;
        const rOut = rp - mod * 1.5;
        el('line', {
          x1: (Math.cos(ang) * rIn).toFixed(1),
          y1: (Math.sin(ang) * rIn).toFixed(1),
          x2: (Math.cos(ang) * rOut).toFixed(1),
          y2: (Math.sin(ang) * rOut).toFixed(1),
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.6',
          'stroke-linecap': 'round',
        }, g);
      }
      el('circle', {
        r: '6.5',
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.2',
      }, g);
      el('circle', { r: '2.5', fill: 'var(--sk-navy)' }, g);
      return g;
    }

    // Build meshing involute-style gears on cheek plate
    // Module m = 4.0: A(14t, R=28), B(11t, R=22), C(9t, R=18)
    // Distances: AB = 50.00, BC = 40.00 exact pitch contacts
    const gearTrain = qs('gear-train');
    gearTrain.querySelectorAll('g').forEach((n) => n.remove());
    const gearA = addGear(gearTrain, 484, 622, 14, 4.0, 'var(--sk-blue-mid)', 4);
    const gearB = addGear(gearTrain, 532.54, 634, 11, 4.0, 'var(--sk-pale-strong)', 3);
    const gearC = addGear(gearTrain, 568.26, 616, 9, 4.0, 'var(--sk-blue-band)', 3);

    // Exact contact angles in radians so teeth drop into opposing valleys
    const phiAB = Math.atan2(634 - 622, 532.54 - 484);
    const phiBC = Math.atan2(616 - 634, 568.26 - 532.54);

    // Build pooled conveyor flying light pages (max 3 simultaneously visible)
    const convLayer = qs('conveyor-pages');
    convLayer.replaceChildren();
    const flyingPool = [];
    for (let i = 0; i < 3; i++) {
      const g = el('g', { opacity: '0', visibility: 'hidden' }, convLayer);
      el('use', { href: '#stamp-on-stack-light-face' }, g);
      flyingPool.push(g);
    }

    // Build stacked sheets inside glass chamber
    // Dark page sits at center y = 582..594 (h=12)
    // Top 6 light pages stack upward: y = 569, 558, 547, 536, 525, 514 (h=8, pitch=11)
    // Bottom 6 light pages fill platen upward: y = 655, 644, 633, 622, 611, 600 (h=8, pitch=11)
    const stackLayer = qs('stack-sheets');
    stackLayer.replaceChildren();
    const topOffsets = [1.5, -1.0, 2.0, -0.5, 1.0, -1.5];
    const botOffsets = [-1.5, 1.0, -0.5, 1.8, -1.2, 0.8];
    const topYs = [569, 558, 547, 536, 525, 514];
    const botYs = [655, 644, 633, 622, 611, 600];

    const lightSheets = []; // ordered by arrival: 0=top0, 1=bot0, 2=top1, 3=bot1 ...
    for (let i = 0; i < 12; i++) {
      const isTop = (i % 2 === 0);
      const slot = Math.floor(i / 2);
      const targetY = isTop ? topYs[slot] : botYs[slot];
      const targetX = 786 + (isTop ? topOffsets[slot] : botOffsets[slot]);
      const g = el('g', { opacity: '0', transform: `translate(${targetX - 310} ${targetY})` }, stackLayer);
      el('rect', {
        x: '0',
        y: '0',
        width: '298',
        height: '8',
        rx: '2.5',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2',
      }, g);
      el('line', {
        x1: '10',
        y1: '4',
        x2: '288',
        y2: '4',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.6',
      }, g);
      lightSheets.push({ el: g, isTop, slot, targetX, targetY });
    }

    // Dark page edge inside stacker (rendered between bottom and top visually via z-order)
    const darkEdge = el('g', { transform: 'translate(785 582)' }, stackLayer);
    el('rect', {
      x: '0',
      y: '0',
      width: '300',
      height: '12',
      rx: '3',
      fill: 'var(--sk-blue-deep)',
      stroke: 'var(--sk-navy)',
      'stroke-width': '2.4',
    }, darkEdge);
    el('rect', {
      x: '124',
      y: '1.5',
      width: '52',
      height: '9',
      rx: '2',
      fill: 'var(--sk-accent)',
    }, darkEdge);
    el('line', {
      x1: '132',
      y1: '6',
      x2: '168',
      y2: '6',
      stroke: 'var(--sk-accent-soft)',
      'stroke-width': '2',
      'stroke-linecap': 'round',
    }, darkEdge);

    this._state = {
      step: 1,
      gearA,
      gearB,
      gearC,
      phiAB,
      phiBC,
      roller1: qs('roller-1'),
      roller2: qs('roller-2'),
      roller3: qs('roller-3'),
      beltTrack: qs('belt-track'),
      diverterFlap: qs('diverter-flap'),
      waitingFan: qs('waiting-fan'),
      flyingPool,
      lightSheets,
      darkEdge,
      emptySlot: qs('empty-slot'),
      presserBar: qs('presser-bar'),
      springL: qs('spring-l'),
      springR: qs('spring-r'),
      drawerClosed: qs('drawer-closed'),
      drawerOpen: qs('drawer-open'),
      drawerCarriage: qs('drawer-carriage'),
      drawerDarkPage: qs('drawer-dark-page'),
      avgTint: qs('avg-tint'),
      avgLines: qs('avg-lines'),
      avgStamp: qs('avg-stamp'),
      leaderStack: qs('leader-stack'),
      leaderDrawer: qs('leader-drawer'),
      inkLg: qs('ink-lg'),
      inkSm: qs('ink-sm'),
      pulses: [qs('pulse-0'), qs('pulse-1'), qs('pulse-2'), qs('pulse-3')],
      last: {},
    };
  },

  step(n, api) {
    if (!this._state) return;
    this._state.step = n >= 2 ? 2 : 1;
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const easeOutCubic = (x) => 1 - Math.pow(1 - clamp(x, 0, 1), 3);
    const easeInOutCubic = (x) => {
      const c = clamp(x, 0, 1);
      return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
    };
    const easeOutBack = (x) => {
      const c = clamp(x, 0, 1);
      const c1 = 1.70158;
      const c3 = c1 + 1;
      return 1 + c3 * Math.pow(c - 1, 3) + c1 * Math.pow(c - 1, 2);
    };
    const springD = (x, yTop, yBot, coils) => {
      const h = Math.max(14, yBot - yTop);
      const seg = h / (coils * 2);
      const amp = 8.5;
      let d = `M${x} ${yTop.toFixed(1)}`;
      for (let i = 1; i < coils * 2; i++) {
        const px = x + (i % 2 === 1 ? -amp : amp);
        const py = yTop + i * seg;
        d += ` L${px.toFixed(1)} ${py.toFixed(1)}`;
      }
      return d + ` L${x} ${yBot.toFixed(1)}`;
    };

    const started = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    const localT = Math.max(0, t - started);

    const NUM_LIGHT = 12;
    let flyingPages = []; // { u, isTop, slot }
    let sheetStates = new Array(NUM_LIGHT).fill(null); // { op, x, y }
    let effectiveN = 1;
    let darkDropY = 0; // 0 = seated inside glass stacker, >0 = descended toward drawer
    let emptySlotOp = 0;
    let drawerReveal = 0; // 0 = closed, 1 = open inspection tray
    let pageUnfold = 0.12;
    let flapTargetDeg = 0;
    let feedEnergy = 0.35; // roller pulse speed multiplier
    let topStackY = 582; // presser rests directly on top surface

    const topYs = [569, 558, 547, 536, 525, 514];
    const botYs = [655, 644, 633, 622, 611, 600];

    if (s.step === 1) {
      // Step 1: 12 light pages slide in one per beat, thickening stack around dark page
      const LEAD = 0.55;
      const BEAT = 1.15;
      const TRAVEL = 0.90;
      const LAND = 0.28;

      let arrivedFloat = 0;
      let maxTopSlot = -1;

      for (let i = 0; i < NUM_LIGHT; i++) {
        const isTop = (i % 2 === 0);
        const slot = Math.floor(i / 2);
        const tLeave = LEAD + i * BEAT;
        const tArrive = tLeave + TRAVEL;
        const targetX = s.lightSheets[i].targetX;
        const targetY = s.lightSheets[i].targetY;

        if (localT >= tLeave && localT < tArrive) {
          const u = (localT - tLeave) / TRAVEL;
          flyingPages.push({ u, isTop, slot });
          flapTargetDeg = isTop ? -22 : 22;
          feedEnergy = Math.max(feedEnergy, 1.0 + 0.35 * Math.sin(u * Math.PI));
        }
        if (localT >= tArrive) {
          const lt = localT - tArrive;
          const p = clamp(lt / LAND, 0, 1);
          const xNow = targetX - 305 * (1 - easeOutCubic(p));
          const bounce = p < 1 ? (1 - p) * Math.sin(p * Math.PI * 2) * (isTop ? -3.0 : 2.5) : 0;
          sheetStates[i] = { op: Math.min(1, p * 3), x: xNow, y: targetY + bounce };
          arrivedFloat += easeOutCubic(clamp(lt / 0.38, 0, 1));
          if (isTop && slot > maxTopSlot) maxTopSlot = slot;
        }
      }

      effectiveN = 1 + arrivedFloat;
      if (maxTopSlot >= 0) {
        topStackY = topYs[maxTopSlot];
      }
      // Subtle flap settle after all pages arrived
      if (localT > LEAD + NUM_LIGHT * BEAT + 0.3) {
        flapTargetDeg = Math.sin(t * 0.9) * 3.5;
      }
    } else {
      // Step 2: seamless repeating loop starting with full stack & pale frame
      // 0.0-1.8: drawer slides out, dark page drops out unchanged, frame stays pale
      // 1.8-6.2: inspection hold
      // 6.2-7.8: drawer slides back in
      // 7.8-8.8: stack clears cleanly to reset to lone dark page
      // 8.8-16.4: quick rebuild batch (12 * 0.56s)
      const CYCLE = 16.4;
      const cT = localT % CYCLE;

      if (cT < 7.8) {
        // Full pale stack held steady on right
        effectiveN = 13;
        topStackY = topYs[5];
        for (let i = 0; i < NUM_LIGHT; i++) {
          const sh = s.lightSheets[i];
          sheetStates[i] = { op: 1, x: sh.targetX, y: sh.targetY };
        }
        flapTargetDeg = Math.sin(t * 1.1) * 3.0;

        let outP = 0;
        if (cT < 1.8) {
          outP = easeInOutCubic(cT / 1.8);
        } else if (cT < 6.2) {
          outP = 1;
        } else {
          outP = 1 - easeInOutCubic((cT - 6.2) / 1.6);
        }
        drawerReveal = outP;
        darkDropY = outP * 108;
        emptySlotOp = clamp((outP - 0.12) * 1.5, 0, 0.95);
        pageUnfold = 0.14 + 0.86 * easeOutCubic(clamp((outP - 0.18) / 0.72, 0, 1));
        feedEnergy = 0.38;
      } else if (cT < 8.8) {
        // Clear light sheets rightward and reset average frame back to dark
        const u = (cT - 7.8) / 1.0;
        const clearEase = easeInOutCubic(u);
        for (let i = 0; i < NUM_LIGHT; i++) {
          const sh = s.lightSheets[i];
          const delay = (NUM_LIGHT - 1 - i) * 0.03;
          const lu = clamp((u - delay) / 0.62, 0, 1);
          const e = easeInOutCubic(lu);
          sheetStates[i] = {
            op: 1 - lu * 0.95,
            x: sh.targetX + e * 335,
            y: sh.targetY,
          };
        }
        effectiveN = 13 - 12 * clearEase;
        topStackY = topYs[5] + (582 - topYs[5]) * easeInOutCubic(clamp((u - 0.25) / 0.75, 0, 1));
        feedEnergy = 0.85;
        flapTargetDeg = Math.sin(u * Math.PI * 2) * 14;
      } else {
        // Quick rebuild batch around the lone dark page
        const rT = cT - 8.8;
        const BEAT2 = 0.56;
        const TRAVEL2 = 0.50;
        const LAND2 = 0.18;
        let arrivedFloat = 0;
        let maxTopSlot = -1;

        for (let i = 0; i < NUM_LIGHT; i++) {
          const isTop = (i % 2 === 0);
          const slot = Math.floor(i / 2);
          const tLeave = i * BEAT2;
          const tArrive = tLeave + TRAVEL2;
          const targetX = s.lightSheets[i].targetX;
          const targetY = s.lightSheets[i].targetY;

          if (rT >= tLeave && rT < tArrive) {
            const u = (rT - tLeave) / TRAVEL2;
            flyingPages.push({ u, isTop, slot });
            flapTargetDeg = isTop ? -22 : 22;
            feedEnergy = Math.max(feedEnergy, 1.35);
          }
          if (rT >= tArrive) {
            const lt = rT - tArrive;
            const p = clamp(lt / LAND2, 0, 1);
            const xNow = targetX - 305 * (1 - easeOutCubic(p));
            sheetStates[i] = { op: Math.min(1, p * 3), x: xNow, y: targetY };
            arrivedFloat += easeOutCubic(clamp(lt / 0.26, 0, 1));
            if (isTop && slot > maxTopSlot) maxTopSlot = slot;
          }
        }
        effectiveN = 1 + arrivedFloat;
        if (maxTopSlot >= 0) topStackY = topYs[maxTopSlot];
      }
    }

    // Smooth continuous rotation (monotonic function of t + gentle rhythm wave)
    const wheelDeg = (t * 92 + 12 * Math.sin(t * 2.1)) * (s.step === 1 ? 1.0 : 0.96);
    const rAngle1 = wheelDeg;
    const rAngle2 = wheelDeg * 1.04;
    const rAngle3 = wheelDeg * 0.98;
    s.roller1.setAttribute('transform', `translate(396 583.5) rotate(${rAngle1.toFixed(1)})`);
    s.roller2.setAttribute('transform', `translate(514 583.5) rotate(${rAngle2.toFixed(1)})`);
    s.roller3.setAttribute('transform', `translate(632 583.5) rotate(${rAngle3.toFixed(1)})`);

    // Exact meshing gear kinematics: A(14t) -> B(11t) -> C(9t)
    const radA = ((t * 48) * Math.PI) / 180;
    const radB = s.phiAB + Math.PI + Math.PI / 11 - (14 / 11) * (radA - s.phiAB);
    const radC = s.phiBC + Math.PI + Math.PI / 9 - (11 / 9) * (radB - s.phiBC);
    s.gearA.setAttribute('transform', `translate(484 622) rotate(${((radA * 180) / Math.PI).toFixed(1)})`);
    s.gearB.setAttribute('transform', `translate(532.54 634) rotate(${((radB * 180) / Math.PI).toFixed(1)})`);
    s.gearC.setAttribute('transform', `translate(568.26 616) rotate(${((radC * 180) / Math.PI).toFixed(1)})`);

    // Moving belt dashes
    const beltOffset = -((t * 44 * (0.65 + 0.35 * Math.min(feedEnergy, 1.3))) % 28);
    s.beltTrack.setAttribute('stroke-dashoffset', beltOffset.toFixed(1));

    // Diverter flap rotation
    s.diverterFlap.setAttribute('transform', `translate(684 574) rotate(${flapTargetDeg.toFixed(1)})`);

    // Quiet breathing motion on supply waiting fan & bottle ink meniscus
    const fanBreath = Math.sin(t * 1.45) * 1.2;
    s.waitingFan.setAttribute('transform', `translate(0 ${fanBreath.toFixed(2)})`);
    const inkBobLg = Math.sin(t * 1.15) * 0.9;
    const inkBobSm = Math.cos(t * 1.55) * 0.8;
    s.inkLg.setAttribute('transform', `translate(0 ${inkBobLg.toFixed(2)})`);
    s.inkSm.setAttribute('transform', `translate(0 ${inkBobSm.toFixed(2)})`);

    // Update flying light pages on conveyor (pooled nodes, zero creation)
    for (let p = 0; p < s.flyingPool.length; p++) {
      const node = s.flyingPool[p];
      if (p < flyingPages.length) {
        const fp = flyingPages[p];
        const u = fp.u;
        let x, y, sx = 1, sy = 1, rot = 0, op = 1;
        if (u < 0.72) {
          const nu = u / 0.72;
          x = 248 + (636 - 248) * easeInOutCubic(nu);
          y = 566 - Math.sin(nu * Math.PI) * 1.5;
          rot = Math.sin(nu * Math.PI) * 2.5;
        } else {
          const nu = (u - 0.72) / 0.28;
          const slotY = fp.isTop ? topYs[fp.slot] + 8 : botYs[fp.slot] + 8;
          x = 636 + (756 - 636) * nu;
          y = 566 + (slotY - 566) * easeInOutCubic(nu);
          sx = 1 - 0.72 * nu;
          sy = 1 - 0.85 * nu;
          rot = (fp.isTop ? -10 : 12) * Math.sin(nu * Math.PI);
          op = 1 - Math.max(0, (nu - 0.82) / 0.18);
        }
        node.setAttribute('visibility', 'visible');
        node.setAttribute('opacity', op.toFixed(2));
        node.setAttribute('transform', `translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${rot.toFixed(1)}) scale(${sx.toFixed(2)} ${sy.toFixed(2)})`);
      } else {
        node.setAttribute('visibility', 'hidden');
        node.setAttribute('opacity', '0');
      }
    }

    // Update stacked light pages inside glass chamber
    for (let i = 0; i < NUM_LIGHT; i++) {
      const st = sheetStates[i];
      const el = s.lightSheets[i].el;
      if (st) {
        el.setAttribute('opacity', st.op.toFixed(2));
        el.setAttribute('transform', `translate(${st.x.toFixed(1)} ${st.y.toFixed(1)})`);
      } else {
        el.setAttribute('opacity', '0');
      }
    }

    // Dark page edge inside stack + empty dashed slot reveal
    s.darkEdge.setAttribute('transform', `translate(785 ${(582 + darkDropY).toFixed(1)})`);
    s.darkEdge.setAttribute('opacity', darkDropY > 82 ? '0' : '1');
    s.emptySlot.setAttribute('opacity', emptySlotOp.toFixed(2));

    // Presser bar + helical springs compress smoothly with stack height + subtle breathing
    const breathPresser = Math.sin(t * 2.1) * 0.55;
    const barY = (topStackY - 9) + breathPresser;
    s.presserBar.setAttribute('transform', `translate(0 ${barY.toFixed(1)})`);
    s.springL.setAttribute('d', springD(837, 482, barY - 4, 5));
    s.springR.setAttribute('d', springD(1033, 482, barY - 4, 5));

    // Inspection drawer closed <-> open transition (strictly hidden in Step 1!)
    if (drawerReveal <= 0.005) {
      s.drawerClosed.setAttribute('opacity', '1');
      s.drawerClosed.setAttribute('visibility', 'visible');
      s.drawerOpen.setAttribute('opacity', '0');
      s.drawerOpen.setAttribute('visibility', 'hidden');
    } else {
      const closedOp = clamp(1 - drawerReveal * 2.4, 0, 1);
      s.drawerClosed.setAttribute('opacity', closedOp.toFixed(2));
      s.drawerClosed.setAttribute('visibility', closedOp > 0.01 ? 'visible' : 'hidden');
      s.drawerOpen.setAttribute('visibility', 'visible');
      s.drawerOpen.setAttribute('opacity', clamp(drawerReveal * 1.4, 0, 1).toFixed(2));
      const slideY = -28 * (1 - drawerReveal);
      s.drawerCarriage.setAttribute('transform', `translate(0 ${slideY.toFixed(1)})`);
      s.drawerDarkPage.setAttribute('transform', `translate(935 762) scale(${(0.92 + 0.08 * pageUnfold).toFixed(2)} ${pageUnfold.toFixed(2)})`);
    }

    // Leader line switches cleanly between dark edge in stack vs dark page in drawer
    const drawerLeader = clamp((drawerReveal - 0.35) / 0.4, 0, 1);
    s.leaderStack.setAttribute('opacity', (1 - drawerLeader).toFixed(2));
    s.leaderDrawer.setAttribute('opacity', drawerLeader.toFixed(2));

    // Right-hand average preview frame: pure linear mean 1 / effectiveN (dark -> pale!)
    const darkFraction = clamp(1 / Math.max(1, effectiveN), 0.075, 1);
    s.avgTint.setAttribute('opacity', darkFraction.toFixed(3));
    s.avgStamp.setAttribute('opacity', (darkFraction * 0.96).toFixed(3));
    s.avgLines.setAttribute('opacity', (0.14 + 0.44 * darkFraction).toFixed(3));

    // Quiet signal flow pulses traveling along conduit from stacker -> average stand
    for (let k = 0; k < 4; k++) {
      const f = ((t * 0.42 + k * 0.25) % 1);
      const px = 1146 + f * 314;
      const pop = Math.sin(f * Math.PI);
      s.pulses[k].setAttribute('cx', px.toFixed(1));
      s.pulses[k].setAttribute('opacity', (0.15 + 0.72 * pop).toFixed(2));
    }
  },

  dispose() {
    this._state = null;
  },
});
