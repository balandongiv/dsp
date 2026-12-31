Scene.register('why-large-steps', (() => {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const PIVOT_X = 1855;
  const PIVOT_Y = 610;
  const X0 = 171;
  const DX = 17.5;
  const TRACE_SPAN = 350;
  const CURSOR_PERIOD = 5.2;
  const ARM_PERIOD = 9.0;
  const FLEX_PERIOD = 4.6;
  const BAND_HALF = 12;

  const CH1_OFFSETS = [2, -6, 8, -4, 6, -10, 26, -26, 10, -6, 8, -10, 4, -8, 28, -26, 10, -4, 8, -6, 2];
  const CH2_OFFSETS = [-4, 8, -10, 26, -24, 10, -6, 4, -8, 10, -4, 6, -10, 4, -8, 8, -26, 26, -10, 6, -2];

  const CH1_STEPS = [];
  const CH2_STEPS = [];
  for (let k = 0; k < CH1_OFFSETS.length - 1; k++) {
    if (Math.abs(CH1_OFFSETS[k + 1] - CH1_OFFSETS[k]) > BAND_HALF * 2) {
      CH1_STEPS.push({
        k,
        ch: 1,
        x: X0 + (k + 1) * DX,
        y1: 695 + CH1_OFFSETS[k],
        y2: 695 + CH1_OFFSETS[k + 1],
        notchY: 727,
      });
    }
    if (Math.abs(CH2_OFFSETS[k + 1] - CH2_OFFSETS[k]) > BAND_HALF * 2) {
      CH2_STEPS.push({
        k,
        ch: 2,
        x: X0 + (k + 1) * DX,
        y1: 773 + CH2_OFFSETS[k],
        y2: 773 + CH2_OFFSETS[k + 1],
        notchY: 805,
      });
    }
  }
  const ALL_LARGE = CH1_STEPS.concat(CH2_STEPS);

  let refs = null;
  let currentStep = 1;
  let stepStartedAt = 0;

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(u) {
    const x = clamp(u, 0, 1);
    return x * x * (3 - 2 * x);
  }

  function cubicPt(p0, p1, p2, p3, u) {
    const m = 1 - u;
    const m2 = m * m;
    const u2 = u * u;
    return {
      x: m2 * m * p0.x + 3 * m2 * u * p1.x + 3 * m * u2 * p2.x + u2 * u * p3.x,
      y: m2 * m * p0.y + 3 * m2 * u * p1.y + 3 * m * u2 * p2.y + u2 * u * p3.y,
      tx: 3 * m2 * (p1.x - p0.x) + 6 * m * u * (p2.x - p1.x) + 3 * u2 * (p3.x - p2.x),
      ty: 3 * m2 * (p1.y - p0.y) + 6 * m * u * (p2.y - p1.y) + 3 * u2 * (p3.y - p2.y),
    };
  }

  function setIfChanged(cache, key, node, attr, value) {
    if (cache[key] !== value) {
      cache[key] = value;
      node.setAttribute(attr, value);
    }
  }

  function buildDialTicks(container) {
    container.replaceChildren();
    for (let i = 0; i < 7; i++) {
      const a = (-215 + i * 41.6) * Math.PI / 180;
      const x1 = (576 + 22 * Math.cos(a)).toFixed(1);
      const y1 = (692 + 22 * Math.sin(a)).toFixed(1);
      const x2 = (576 + 26.5 * Math.cos(a)).toFixed(1);
      const y2 = (692 + 26.5 * Math.sin(a)).toFixed(1);
      el('line', {
        x1, y1, x2, y2,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2',
        'stroke-linecap': 'round',
      }, container);
    }
  }

  function buildAmberOverlays(hiLayer, stepLayer) {
    hiLayer.replaceChildren();
    stepLayer.replaceChildren();
    const items = [];
    for (let i = 0; i < ALL_LARGE.length; i++) {
      const st = ALL_LARGE[i];
      const top = Math.min(st.y1, st.y2);
      const h = Math.abs(st.y2 - st.y1);
      const hiG = el('g', { opacity: '0.28' }, hiLayer);
      el('rect', {
        x: (st.x - 6).toFixed(1),
        y: (top - 2).toFixed(1),
        width: '12',
        height: (h + 4).toFixed(1),
        rx: '3',
        fill: 'var(--sk-accent-soft)',
      }, hiG);

      const stG = el('g', { opacity: '0.28' }, stepLayer);
      el('line', {
        x1: st.x.toFixed(1),
        y1: st.y1.toFixed(1),
        x2: st.x.toFixed(1),
        y2: st.y2.toFixed(1),
        stroke: 'var(--sk-accent)',
        'stroke-width': '5.2',
        'stroke-linecap': 'round',
      }, stG);
      el('circle', {
        cx: st.x.toFixed(1),
        cy: st.y1.toFixed(1),
        r: '3.6',
        fill: 'var(--sk-accent)',
      }, stG);
      el('circle', {
        cx: st.x.toFixed(1),
        cy: st.y2.toFixed(1),
        r: '3.6',
        fill: 'var(--sk-accent)',
      }, stG);
      el('rect', {
        x: (st.x - 4).toFixed(1),
        y: (st.notchY - 2).toFixed(1),
        width: '8',
        height: '4.5',
        rx: '2',
        fill: 'var(--sk-accent)',
      }, stG);

      items.push({ ch: st.ch, x: st.x, hiG, stG, lastOp: '' });
    }
    return items;
  }

  return {
    setup(api) {
      const root = api.slide;
      const q = (id) => root.querySelector('#why-large-steps-' + id);

      const dialTicks = q('dial-ticks');
      const hiLayer = q('trace-amber-highlights');
      const stepLayer = q('trace-amber-steps');
      buildDialTicks(dialTicks);
      const amberItems = buildAmberOverlays(hiLayer, stepLayer);

      refs = {
        armPivot: q('arm-pivot'),
        wrist: q('wrist-joint'),
        belly1: q('belly-ch1'),
        belly2: q('belly-ch2'),
        fingers: [
          { p1: q('index-p1'), p2: q('index-p2'), p3: q('index-p3'), phase: 0.0, amp: 1.0, base: [-2, -8, -6] },
          { p1: q('middle-p1'), p2: q('middle-p2'), p3: q('middle-p3'), phase: 0.55, amp: 1.08, base: [-4, -10, -7] },
          { p1: q('ring-p1'), p2: q('ring-p2'), p3: q('ring-p3'), phase: 1.1, amp: 1.0, base: [-6, -12, -8] },
          { p1: q('pinky-p1'), p2: q('pinky-p2'), p3: q('pinky-p3'), phase: 1.65, amp: 0.85, base: [-8, -14, -8] },
        ],
        thumb1: q('thumb-p1'),
        thumb2: q('thumb-p2'),
        cable1: q('cable-1'),
        cable2: q('cable-2'),
        clips: [q('clip-0'), q('clip-1'), q('clip-2')],
        leaderLine: q('leader-few'),
        leaderDot: q('leader-dot'),
        thresholdLayer: q('threshold-layer'),
        hiLayer,
        stepLayer,
        amberItems,
        cursor: q('cursor'),
        led1Dot: q('led1-dot'),
        led2Dot: q('led2-dot'),
        elec1Dot: q('elec1-dot'),
        elec2Dot: q('elec2-dot'),
        elec1Pulse: q('elec1-pulse'),
        elec2Pulse: q('elec2-pulse'),
        cache: {},
      };

      currentStep = 1;
      stepStartedAt = 0;
    },

    step(n, api) {
      currentStep = n < 1 ? 1 : n > 2 ? 2 : n;
      stepStartedAt = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    },

    draw(api, t) {
      if (!refs) return;
      const cache = refs.cache;
      const stepT = Math.max(0, t - (typeof api.stepStarted === 'number' ? api.stepStarted : stepStartedAt));
      const s2Mix = currentStep >= 2 ? smoothstep(stepT / 0.55) : 0;

      // 1. Gentle forearm sweep around the elbow pivot (-5.5 to +9.5 deg)
      const armDeg = 2.0 + 7.5 * Math.sin((t * Math.PI * 2) / ARM_PERIOD - 0.35);
      const armRad = (armDeg * Math.PI) / 180;
      const cA = Math.cos(armRad);
      const sA = Math.sin(armRad);
      refs.armPivot.setAttribute(
        'transform',
        `translate(${PIVOT_X} ${PIVOT_Y}) rotate(${armDeg.toFixed(3)})`
      );

      // Subtle wrist follow-through lagging slightly behind the elbow arc
      const wristDeg = -2.2 * Math.sin((t * Math.PI * 2) / ARM_PERIOD - 1.0);
      refs.wrist.setAttribute('transform', `translate(-615 0) rotate(${wristDeg.toFixed(3)})`);

      // 2. Sequential finger flexion wave (independent rhythm from the sweep)
      const wFlex = (t * Math.PI * 2) / FLEX_PERIOD;
      let flexSum = 0;
      for (let i = 0; i < refs.fingers.length; i++) {
        const f = refs.fingers[i];
        const raw = 0.5 - 0.5 * Math.cos(wFlex - f.phase);
        const curl = raw * raw * (3 - 2 * raw) * f.amp;
        flexSum += curl;
        const a1 = f.base[0] - 26 * curl;
        const a2 = f.base[1] - 32 * curl;
        const a3 = f.base[2] - 21 * curl;
        f.p1.setAttribute('transform', `rotate(${a1.toFixed(2)})`);
        const p2Off = i === 0 ? -60 : i === 1 ? -68 : i === 2 ? -62 : -48;
        const p3Off = i === 0 ? -39 : i === 1 ? -44 : i === 2 ? -40 : -32;
        f.p2.setAttribute('transform', `translate(${p2Off} 0) rotate(${a2.toFixed(2)})`);
        f.p3.setAttribute('transform', `translate(${p3Off} 0) rotate(${a3.toFixed(2)})`);
      }

      // Gentle thumb opposition tracking the wave
      const thumbCurl = 0.5 - 0.5 * Math.cos(wFlex - 0.35);
      refs.thumb1.setAttribute('transform', `rotate(${(38 - 11 * thumbCurl).toFixed(2)})`);
      refs.thumb2.setAttribute('transform', `translate(-52 0) rotate(${(-14 - 14 * thumbCurl).toFixed(2)})`);

      // Subtle contraction bulge in the two forearm muscle bellies
      const bScale1 = 1 + 0.055 * (flexSum / 4);
      const bScale2 = 1 + 0.07 * (0.5 - 0.5 * Math.cos(wFlex - 1.1));
      refs.belly1.setAttribute('transform', `translate(0 -26) scale(1 ${bScale1.toFixed(3)}) translate(0 26)`);
      refs.belly2.setAttribute('transform', `translate(0 30) scale(1 ${bScale2.toFixed(3)}) translate(0 -30)`);

      // 3. Dynamic leader tracking the moving top edge of the electrode sleeve
      const topX = -265;
      const topY = -92;
      const lX = PIVOT_X + topX * cA - topY * sA;
      const lY = PIVOT_Y + topX * sA + topY * cA;
      refs.leaderLine.setAttribute('x2', lX.toFixed(1));
      refs.leaderLine.setAttribute('y2', (lY - 2).toFixed(1));
      refs.leaderDot.setAttribute('cx', lX.toFixed(1));
      refs.leaderDot.setAttribute('cy', (lY - 2).toFixed(1));

      // 4. Twin cable pair flexing dynamically from sleeve boot into box jacks
      const bootX = -304;
      const bootY = 98;
      const sx1 = PIVOT_X + (bootX - 8) * cA - bootY * sA;
      const sy1 = PIVOT_Y + (bootX - 8) * sA + bootY * cA;
      const sx2 = PIVOT_X + (bootX + 8) * cA - bootY * sA;
      const sy2 = PIVOT_Y + (bootX + 8) * sA + bootY * cA;

      const sway = 2.6 * Math.sin(t * 1.9);
      const sag = (sy1 - 650) * 0.14;
      const p0a = { x: sx1, y: sy1 };
      const p1a = { x: sx1 - sA * 68 - 22, y: sy1 + cA * 68 };
      const mA = { x: 1094 + sway * 1.8, y: 814 + sag + sway * 0.4 };
      const p2a = { x: 1320, y: 816 + sag * 0.6 };
      const p3a = { x: 868, y: 812 + sag * 0.35 };
      const p4a = { x: 730, y: 760 };
      const endA = { x: 626, y: 746 };

      const p0b = { x: sx2, y: sy2 };
      const p1b = { x: sx2 - sA * 76 - 16, y: sy2 + cA * 76 };
      const mB = { x: 1100 + sway * 1.8, y: 825 + sag + sway * 0.4 };
      const p2b = { x: 1338, y: 827 + sag * 0.6 };
      const p3b = { x: 874, y: 823 + sag * 0.35 };
      const p4b = { x: 736, y: 780 };
      const endB = { x: 626, y: 774 };

      refs.cable1.setAttribute(
        'd',
        `M${p0a.x.toFixed(1)} ${p0a.y.toFixed(1)} C${p1a.x.toFixed(1)} ${p1a.y.toFixed(1)} ${p2a.x.toFixed(1)} ${p2a.y.toFixed(1)} ${mA.x.toFixed(1)} ${mA.y.toFixed(1)} C${p3a.x.toFixed(1)} ${p3a.y.toFixed(1)} ${p4a.x.toFixed(1)} ${p4a.y.toFixed(1)} ${endA.x} ${endA.y}`
      );
      refs.cable2.setAttribute(
        'd',
        `M${p0b.x.toFixed(1)} ${p0b.y.toFixed(1)} C${p1b.x.toFixed(1)} ${p1b.y.toFixed(1)} ${p2b.x.toFixed(1)} ${p2b.y.toFixed(1)} ${mB.x.toFixed(1)} ${mB.y.toFixed(1)} C${p3b.x.toFixed(1)} ${p3b.y.toFixed(1)} ${p4b.x.toFixed(1)} ${p4b.y.toFixed(1)} ${endB.x} ${endB.y}`
      );

      // Update the 3 molded clips sitting along the twin cable centerline
      const clipSpec = [
        { seg: 0, u: 0.45 },
        { seg: 0, u: 0.99 },
        { seg: 1, u: 0.56 },
      ];
      for (let i = 0; i < clipSpec.length; i++) {
        const sp = clipSpec[i];
        const ptA = sp.seg === 0
          ? cubicPt(p0a, p1a, p2a, mA, sp.u)
          : cubicPt(mA, p3a, p4a, endA, sp.u);
        const ptB = sp.seg === 0
          ? cubicPt(p0b, p1b, p2b, mB, sp.u)
          : cubicPt(mB, p3b, p4b, endB, sp.u);
        const cx = (ptA.x + ptB.x) * 0.5;
        const cy = (ptA.y + ptB.y) * 0.5;
        const ang = (Math.atan2(ptA.ty + ptB.ty, ptA.tx + ptB.tx) * 180) / Math.PI;
        refs.clips[i].setAttribute(
          'transform',
          `translate(${cx.toFixed(1)} ${cy.toFixed(1)}) rotate(${ang.toFixed(1)})`
        );
      }

      // 5. Running cursor across both unscaled traces
      const uCur = ((t % CURSOR_PERIOD) + CURSOR_PERIOD) % CURSOR_PERIOD / CURSOR_PERIOD;
      const curX = X0 + uCur * TRACE_SPAN;
      refs.cursor.setAttribute('transform', `translate(${curX.toFixed(1)} 0)`);

      // Step 2 reveals dashed threshold band & amber step markers cleanly
      const s2Str = s2Mix.toFixed(3);
      setIfChanged(cache, 's2Layer', refs.thresholdLayer, 'opacity', s2Str);
      setIfChanged(cache, 's2Hi', refs.hiLayer, 'opacity', s2Str);
      setIfChanged(cache, 's2St', refs.stepLayer, 'opacity', s2Str);

      let hit1 = 0;
      let hit2 = 0;
      if (s2Mix > 0.005) {
        for (let i = 0; i < refs.amberItems.length; i++) {
          const item = refs.amberItems[i];
          const passed = curX >= item.x - 4;
          const dist = Math.abs(curX - item.x);
          if (dist < 22) {
            const p = 1 - dist / 22;
            if (item.ch === 1) hit1 = Math.max(hit1, p);
            else hit2 = Math.max(hit2, p);
          }
          const op = passed ? '1' : '0.32';
          if (item.lastOp !== op) {
            item.lastOp = op;
            item.stG.setAttribute('opacity', op);
            item.hiG.setAttribute('opacity', passed ? '0.9' : '0.22');
          }
        }
      }

      // Quiet idle pulse for Step 1, amber trigger flash when crossing large steps in Step 2
      const idle1 = 0.25 + 0.2 * Math.sin(t * 2.2);
      const idle2 = 0.25 + 0.2 * Math.sin(t * 2.2 + 1.4);
      const hot1 = s2Mix * hit1;
      const hot2 = s2Mix * hit2;

      setIfChanged(cache, 'l1Fill', refs.led1Dot, 'fill', hot1 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'l2Fill', refs.led2Dot, 'fill', hot2 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'e1Fill', refs.elec1Dot, 'fill', hot1 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'e2Fill', refs.elec2Dot, 'fill', hot2 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');

      setIfChanged(cache, 'e1Strk', refs.elec1Pulse, 'stroke', hot1 > 0.15 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'e2Strk', refs.elec2Pulse, 'stroke', hot2 > 0.15 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      refs.elec1Pulse.setAttribute('r', (22 + 7 * (hot1 > 0.15 ? hot1 : idle1 * 0.45)).toFixed(1));
      refs.elec1Pulse.setAttribute('opacity', (hot1 > 0.15 ? hot1 * 0.95 : idle1 * 0.55).toFixed(2));
      refs.elec2Pulse.setAttribute('r', (22 + 7 * (hot2 > 0.15 ? hot2 : idle2 * 0.45)).toFixed(1));
      refs.elec2Pulse.setAttribute('opacity', (hot2 > 0.15 ? hot2 * 0.95 : idle2 * 0.55).toFixed(2));
    },

    dispose() {
      refs = null;
    },
  };
})());
