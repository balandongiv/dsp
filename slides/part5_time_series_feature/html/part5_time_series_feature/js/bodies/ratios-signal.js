Scene.register('ratios-signal', (() => {
  const NS = 'http://www.w3.org/2000/svg';

  const WIN_X0 = 507;
  const WIN_DX = 30;
  const WIN_LEFT = 482;
  const WIN_W = 260;
  const Y_SCALE = 7.5;

  const SCALE_X0 = 800;
  const SCALE_PX = 52;
  const GATE_X = 767.5;

  const BEAT_DUR = 0.5;
  const FRAME_PERIOD = 4.0;
  const CYCLE_4 = 9.0;

  const CAGE_RATIO = 0.5 * (1 - 7.6 / 45);

  const LANE_DEFS = [
    {
      id: 'a',
      y0: 396,
      railY: 417,
      color: 'var(--sk-blue-mid)',
      soft: 'var(--sk-pale-strong)',
      stagger: 0,
      stagger4: 0,
    },
    {
      id: 'b',
      y0: 485,
      railY: 506,
      color: 'var(--sk-accent)',
      soft: 'var(--sk-accent-soft)',
      stagger: 0.08,
      stagger4: 0.12,
    },
    {
      id: 'c',
      y0: 574,
      railY: 595,
      color: 'var(--sk-blue-band)',
      soft: 'var(--sk-pale-strong)',
      stagger: 0.16,
      stagger4: 0.06,
    },
  ];

  let state = null;
  let currentStep = 0;

  const attrCache = new WeakMap();

  function setAttr(el, attr, val) {
    if (!el) return;
    let map = attrCache.get(el);
    if (!map) {
      map = Object.create(null);
      attrCache.set(el, map);
    }
    const str = String(val);
    if (map[attr] === str) return;
    map[attr] = str;
    el.setAttribute(attr, str);
  }

  function setText(el, str) {
    if (el && el.textContent !== str) el.textContent = str;
  }

  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, String(attrs[k]));
        }
      }
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  function clearChildren(el) {
    if (!el) return;
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function easeOutCubic(u) {
    const t = clamp01(u);
    const inv = 1 - t;
    return 1 - inv * inv * inv;
  }

  function easeInOutCubic(u) {
    const t = clamp01(u);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function smoothstep(u) {
    const t = clamp01(u);
    return t * t * (3 - 2 * t);
  }

  function xForRatio(v) {
    return SCALE_X0 + v * SCALE_PX;
  }

  function yForSample(y0, v) {
    return y0 - v * Y_SCALE;
  }

  function fmtRatio(v) {
    return v >= 10 ? v.toFixed(1) : v.toFixed(2);
  }

  function calcStats(arr) {
    const n = arr.length;
    let sumAbs = 0;
    let sumSq = 0;
    let sumSqrt = 0;
    let peak = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(arr[i]);
      sumAbs += a;
      sumSq += a * a;
      sumSqrt += Math.sqrt(a);
      if (a > peak) peak = a;
    }
    const mav = sumAbs / n;
    const rms = Math.sqrt(sumSq / n);
    const meanSqrt = sumSqrt / n;
    const sra = meanSqrt * meanSqrt;
    const ratios = [
      { num: rms, den: mav, val: mav > 0 ? rms / mav : 0 },
      { num: peak, den: mav, val: mav > 0 ? peak / mav : 0 },
      { num: peak, den: sra, val: sra > 0 ? peak / sra : 0 },
    ];
    return {
      peak,
      mav,
      rms,
      sra,
      ratios,
      xs: ratios.map((r) => xForRatio(r.val)),
      labels: ratios.map((r) => fmtRatio(r.val)),
    };
  }

  function buildStemGroup(lane, parent) {
    const shiftG = svgEl('g', {}, parent);
    const stems = [];
    for (let k = 0; k < 10; k++) {
      const x = WIN_X0 + (k - 1) * WIN_DX;
      const line = svgEl('line', {
        x1: x,
        x2: x,
        y1: lane.y0,
        y2: lane.y0,
        stroke: lane.color,
        'stroke-width': 3.6,
        'stroke-linecap': 'round',
      }, shiftG);
      const dot = svgEl('circle', {
        cx: x,
        cy: lane.y0,
        r: 4.5,
        fill: lane.color,
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.8,
      }, shiftG);
      stems.push({ line, dot });
    }
    const liveRing = svgEl('circle', {
      cx: WIN_X0 + 7 * WIN_DX,
      cy: lane.y0,
      r: 8,
      fill: 'none',
      stroke: lane.color,
      'stroke-width': 2.2,
      opacity: 0,
    }, parent);
    return { shiftG, stems, liveRing };
  }

  function buildGuideGroup(lane, parent) {
    const sweepBar = svgEl('rect', {
      x: WIN_LEFT,
      y: lane.y0 - 34,
      width: 26,
      height: 68,
      rx: 3,
      fill: lane.soft,
      opacity: 0,
    }, parent);
    const denBand = svgEl('rect', {
      x: WIN_LEFT,
      y: lane.y0,
      width: WIN_W,
      height: 0,
      fill: lane.soft,
      opacity: 0,
    }, parent);
    const denLine = svgEl('line', {
      x1: WIN_LEFT,
      x2: WIN_LEFT + WIN_W,
      y1: lane.y0,
      y2: lane.y0,
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.4,
      'stroke-dasharray': '7 5',
      'stroke-linecap': 'round',
      opacity: 0,
    }, parent);
    const numLine = svgEl('line', {
      x1: WIN_LEFT,
      x2: WIN_LEFT + WIN_W,
      y1: lane.y0,
      y2: lane.y0,
      stroke: lane.color,
      'stroke-width': 3.2,
      'stroke-linecap': 'round',
      opacity: 0,
    }, parent);
    return { sweepBar, denBand, denLine, numLine };
  }

  function buildMarks(lane, stats, parent) {
    const marks = [];
    for (let m = 0; m < 3; m++) {
      const mx = stats.xs[m];
      const g = svgEl('g', {
        transform: `translate(${mx.toFixed(1)}, ${lane.railY})`,
        opacity: 0,
      }, parent);
      const tickH = m === 0 ? -22 : m === 1 ? -28 : -34;
      svgEl('line', {
        x1: 0,
        y1: 0,
        x2: 0,
        y2: tickH,
        stroke: lane.color,
        'stroke-width': 2.4,
        'stroke-linecap': 'round',
        'stroke-dasharray': m === 2 ? 'none' : '4 4',
      }, g);
      if (m === 0) {
        svgEl('circle', {
          cx: 0,
          cy: 0,
          r: 5.2,
          fill: 'var(--sk-card)',
          stroke: lane.color,
          'stroke-width': 2.8,
        }, g);
      } else if (m === 1) {
        svgEl('rect', {
          x: -5.2,
          y: -5.2,
          width: 10.4,
          height: 10.4,
          rx: 2,
          fill: 'var(--sk-card)',
          stroke: lane.color,
          'stroke-width': 2.8,
        }, g);
      } else {
        svgEl('polygon', {
          points: '0,-7 6.8,0 0,7 -6.8,0',
          fill: lane.color,
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
          'stroke-linejoin': 'round',
        }, g);
      }
      marks.push({ g, x: mx });
    }
    return marks;
  }

  function buildTransferPair(lane, parent) {
    const g = svgEl('g', { opacity: 0 }, parent);
    svgEl('rect', {
      x: -15,
      y: -20,
      width: 30,
      height: 39,
      rx: 5,
      fill: 'var(--sk-card)',
      stroke: lane.color,
      'stroke-width': 2.2,
    }, g);
    const numBar = svgEl('rect', {
      x: -9.5,
      y: 15,
      width: 7.5,
      height: 0,
      fill: lane.color,
      stroke: 'var(--sk-navy)',
      'stroke-width': 1.4,
    }, g);
    const denBar = svgEl('rect', {
      x: 2,
      y: 15,
      width: 7.5,
      height: 0,
      fill: lane.soft,
      stroke: 'var(--sk-navy)',
      'stroke-width': 1.4,
    }, g);
    svgEl('line', {
      x1: -11.5,
      y1: 15,
      x2: 11.5,
      y2: 15,
      stroke: 'var(--sk-navy)',
      'stroke-width': 2,
      'stroke-linecap': 'round',
    }, g);
    return { g, numBar, denBar };
  }

  function setup(api) {
    const root = api && api.slide;
    if (!root) return;

    const sig = typeof Signals !== 'undefined' ? Signals : null;
    if (!sig || !Array.isArray(sig.A) || !Array.isArray(sig.B)) {
      state = null;
      return;
    }

    const datasets = [
      sig.A,
      sig.B,
      Array.isArray(sig.C) && sig.C.length > 0 ? sig.C : [0, 0, 4, 2, 2, 2, 2, 0],
    ];

    const $ = (id) => root.querySelector('#ratios-signal-' + id);

    const shaftSpin = $('shaft-spin');
    const bearingCage = $('bearing-cage');
    const transferGroup = $('transfer');
    clearChildren(transferGroup);

    const lanes = LANE_DEFS.map((def, i) => {
      const data = datasets[i];
      const stats = calcStats(data);
      const guidesGroup = $('guides-' + def.id);
      const stemsGroup = $('stems-' + def.id);
      const marksGroup = $('marks-' + def.id);
      clearChildren(guidesGroup);
      clearChildren(stemsGroup);
      clearChildren(marksGroup);

      const guides = buildGuideGroup(def, guidesGroup);
      const stemUI = buildStemGroup(def, stemsGroup);
      const marks = buildMarks(def, stats, marksGroup);
      const tx = buildTransferPair(def, transferGroup);
      const valText = $('val-' + def.id);
      const valBox = valText ? valText.previousElementSibling : null;

      return {
        id: def.id,
        y0: def.y0,
        railY: def.railY,
        color: def.color,
        soft: def.soft,
        stagger: def.stagger,
        stagger4: def.stagger4,
        data,
        stats,
        guides,
        stemUI,
        marks,
        tx,
        gate: $('gate-' + def.id),
        trail: $('trail-' + def.id),
        runner: $('runner-' + def.id),
        body: $('body-' + def.id),
        valText,
        valBox,
        lastBaseIdx: -1,
      };
    });

    state = { shaftSpin, bearingCage, lanes };
    draw(api, 0, 0);
  }

  function step(n, api) {
    currentStep = Math.max(0, Math.min(4, Number(n) || 0));
    if (state && api) {
      const t = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      draw(api, t, 0);
    }
  }

  function evalLaneState(lane, stepNum, localT) {
    const r = lane.stats.ratios;
    const xs = lane.stats.xs;
    const labels = lane.stats.labels;

    let rx = SCALE_X0;
    let label = '–';
    let guideNum = r[0].num;
    let guideDen = r[0].den;
    let guideOp = 0;
    let scanX = -1;
    let scanOp = 0;
    let txActive = false;
    let txX = 738;
    let txNum = r[0].num;
    let txDen = r[0].den;
    let txOp = 0;
    let flash = 0;
    const markOps = [0, 0, 0];

    function applyScan(elapsed, dur) {
      if (elapsed >= 0 && elapsed <= dur) {
        const u = elapsed / dur;
        scanX = lerp(WIN_LEFT, WIN_LEFT + WIN_W - 26, easeInOutCubic(u));
        scanOp = Math.sin(u * Math.PI) * 0.55;
      }
    }

    function applyPulse(elapsed, dur, startX, endX, pNum, pDen) {
      if (elapsed >= 0 && elapsed <= dur) {
        const u = elapsed / dur;
        txActive = true;
        txNum = pNum;
        txDen = pDen;
        txX = lerp(startX, endX, easeInOutCubic(u));
        if (u < 0.14) txOp = u / 0.14;
        else if (u > 0.86) txOp = (1 - u) / 0.14;
        else txOp = 1;
      }
    }

    if (stepNum <= 0) {
      return { rx, label, guideNum, guideDen, guideOp, scanX, scanOp, txActive, txX, txNum, txDen, txOp, flash, markOps };
    }

    if (stepNum === 1) {
      const lt = localT - lane.stagger;
      guideNum = r[0].num;
      guideDen = r[0].den;
      guideOp = smoothstep((localT - 0.22) / 0.48);

      applyScan(localT, 0.72);
      applyPulse(lt - 0.42, 0.54, 738, SCALE_X0 - 18, r[0].num, r[0].den);

      if (lt >= 0.96) {
        label = labels[0];
        flash = Math.max(0, 1 - (lt - 0.96) / 0.45);
        const moveU = easeOutCubic((lt - 0.96) / 0.62);
        rx = lerp(SCALE_X0, xs[0], moveU);
      }

      if (localT >= 3.2) {
        const rp = (localT - 3.2) % FRAME_PERIOD;
        applyScan(rp, 0.68);
        const pDur = 0.65;
        applyPulse(rp - 0.1 - lane.stagger, pDur, 738, xs[0] - 18, r[0].num, r[0].den);
        const hitT = rp - 0.1 - lane.stagger - pDur;
        if (hitT >= 0 && hitT < 0.42) {
          flash = Math.max(flash, 1 - hitT / 0.42);
        }
      }
      return { rx, label, guideNum, guideDen, guideOp, scanX, scanOp, txActive, txX, txNum, txDen, txOp, flash, markOps };
    }

    if (stepNum === 2) {
      const lt = localT - lane.stagger;
      const morphU = easeInOutCubic(localT / 0.65);
      guideNum = lerp(r[0].num, r[1].num, morphU);
      guideDen = lerp(r[0].den, r[1].den, morphU);
      guideOp = 1;

      applyScan(localT, 0.70);
      applyPulse(lt - 0.42, 0.58, 738, xs[0] - 18, r[1].num, r[1].den);

      if (lt < 1.0) {
        rx = xs[0];
        label = labels[0];
      } else {
        label = labels[1];
        flash = Math.max(0, 1 - (lt - 1.0) / 0.45);
        const moveU = easeOutCubic((lt - 1.0) / 0.68);
        rx = lerp(xs[0], xs[1], moveU);
        markOps[0] = clamp01((moveU - 0.08) / 0.25);
      }

      if (localT >= 3.2) {
        const rp = (localT - 3.2) % FRAME_PERIOD;
        applyScan(rp, 0.68);
        const pDur = lane.id === 'b' ? 0.78 : 0.66;
        applyPulse(rp - 0.1 - lane.stagger, pDur, 738, xs[1] - 18, r[1].num, r[1].den);
        const hitT = rp - 0.1 - lane.stagger - pDur;
        if (hitT >= 0 && hitT < 0.42) {
          flash = Math.max(flash, 1 - hitT / 0.42);
        }
      }
      return { rx, label, guideNum, guideDen, guideOp, scanX, scanOp, txActive, txX, txNum, txDen, txOp, flash, markOps };
    }

    if (stepNum === 3) {
      const lt = localT - lane.stagger;
      const morphU = easeInOutCubic(localT / 0.75);
      guideNum = lerp(r[1].num, r[2].num, morphU);
      guideDen = lerp(r[1].den, r[2].den, morphU);
      guideOp = 1;
      markOps[0] = 0.95;

      applyScan(localT, 0.75);
      applyPulse(lt - 0.42, 0.62, 738, xs[1] - 18, r[2].num, r[2].den);

      if (lt < 1.04) {
        rx = xs[1];
        label = labels[1];
      } else {
        label = labels[2];
        flash = Math.max(0, 1 - (lt - 1.04) / 0.48);
        const moveDur = lane.id === 'b' ? 0.92 : 0.65;
        const moveU = easeOutCubic((lt - 1.04) / moveDur);
        rx = lerp(xs[1], xs[2], moveU);
        markOps[1] = clamp01((moveU - 0.08) / 0.25);
      }

      if (localT >= 3.4) {
        const rp = (localT - 3.4) % FRAME_PERIOD;
        applyScan(rp, 0.68);
        const pDur = lane.id === 'b' ? 1.15 : 0.74;
        applyPulse(rp - 0.1 - lane.stagger, pDur, 738, xs[2] - 18, r[2].num, r[2].den);
        const hitT = rp - 0.1 - lane.stagger - pDur;
        if (hitT >= 0 && hitT < 0.42) {
          flash = Math.max(flash, 1 - hitT / 0.42);
        }
      }
      return { rx, label, guideNum, guideDen, guideOp, scanX, scanOp, txActive, txX, txNum, txDen, txOp, flash, markOps };
    }

    // Step 4: seamless 9.0 s repeating cycle starting and holding on Clearance (3.75 s total hold)
    const p = ((localT % CYCLE_4) + CYCLE_4) % CYCLE_4;
    const lp = ((p - lane.stagger4) % CYCLE_4 + CYCLE_4) % CYCLE_4;
    guideOp = 1;

    if (lp < 2.6) {
      rx = xs[2];
      label = labels[2];
      guideNum = r[2].num;
      guideDen = r[2].den;
      applyScan(lp - 0.25, 0.70);
      const pDur = lane.id === 'b' ? 1.05 : 0.72;
      applyPulse(lp - 0.55, pDur, 738, xs[2] - 18, r[2].num, r[2].den);
      const hitT = lp - 0.55 - pDur;
      if (hitT >= 0 && hitT < 0.42) flash = 1 - hitT / 0.42;
    } else if (lp < 3.3) {
      const u = easeInOutCubic((lp - 2.6) / 0.7);
      rx = lerp(xs[2], xs[0], u);
      guideNum = lerp(r[2].num, r[0].num, u);
      guideDen = lerp(r[2].den, r[0].den, u);
      label = lp < 3.15 ? labels[2] : labels[0];
      applyPulse(lp - 2.6, 0.55, 738, xs[0] - 18, r[0].num, r[0].den);
      if (lp >= 3.15) flash = Math.max(0, 1 - (lp - 3.15) / 0.42);
    } else if (lp < 4.5) {
      rx = xs[0];
      label = labels[0];
      guideNum = r[0].num;
      guideDen = r[0].den;
      if (lp < 3.57) flash = Math.max(0, 1 - (lp - 3.15) / 0.42);
      applyScan(lp - 4.35, 0.60);
    } else if (lp < 5.65) {
      const mU = easeInOutCubic((lp - 4.5) / 0.55);
      guideNum = lerp(r[0].num, r[1].num, mU);
      guideDen = lerp(r[0].den, r[1].den, mU);
      applyScan(lp - 4.35, 0.60);
      applyPulse(lp - 4.5, 0.50, 738, xs[0] - 18, r[1].num, r[1].den);
      if (lp < 5.0) {
        rx = xs[0];
        label = labels[0];
      } else {
        label = labels[1];
        flash = Math.max(0, 1 - (lp - 5.0) / 0.42);
        rx = lerp(xs[0], xs[1], easeOutCubic((lp - 5.0) / 0.65));
      }
    } else if (lp < 6.5) {
      rx = xs[1];
      label = labels[1];
      guideNum = r[1].num;
      guideDen = r[1].den;
      applyScan(lp - 6.35, 0.60);
    } else if (lp < 7.85) {
      const mU = easeInOutCubic((lp - 6.5) / 0.60);
      guideNum = lerp(r[1].num, r[2].num, mU);
      guideDen = lerp(r[1].den, r[2].den, mU);
      applyScan(lp - 6.35, 0.60);
      applyPulse(lp - 6.5, 0.55, 738, xs[1] - 18, r[2].num, r[2].den);
      if (lp < 7.05) {
        rx = xs[1];
        label = labels[1];
      } else {
        label = labels[2];
        flash = Math.max(0, 1 - (lp - 7.05) / 0.45);
        rx = lerp(xs[1], xs[2], easeOutCubic((lp - 7.05) / 0.80));
      }
    } else {
      rx = xs[2];
      label = labels[2];
      guideNum = r[2].num;
      guideDen = r[2].den;
    }

    for (let m = 0; m < 3; m++) {
      const dist = Math.abs(rx - xs[m]);
      const vis = clamp01((dist - 10) / 14);
      markOps[m] = vis * (xs[m] < rx ? 0.92 : 0.36);
    }

    return { rx, label, guideNum, guideDen, guideOp, scanX, scanOp, txActive, txX, txNum, txDen, txOp, flash, markOps };
  }

  function draw(api, t) {
    if (!state) return;

    const time = typeof t === 'number' && Number.isFinite(t) ? t : 0;
    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const localT = Math.max(0, time - stepStarted);

    // Continuous smooth beat-step scroll synchronized with the rotating shaft
    const rawBeat = time / BEAT_DUR;
    const bIdx = Math.floor(rawBeat);
    const bFrac = rawBeat - bIdx;
    const uBeat = bFrac < 0.58 ? bFrac / 0.58 : 1;
    const easeBeat = smoothstep(uBeat);
    const scrollPos = bIdx + easeBeat;

    const shaftDeg = (scrollPos * 45) % 360;
    const cageDeg = (scrollPos * 45 * CAGE_RATIO) % 360;
    setAttr(state.shaftSpin, 'transform', `rotate(${shaftDeg.toFixed(2)})`);
    setAttr(state.bearingCage, 'transform', `rotate(${cageDeg.toFixed(2)})`);

    const activeSampleSlotIdx = Math.round(scrollPos);
    const kickEnv = bFrac >= 0.52 ? Math.sin(clamp01((bFrac - 0.52) / 0.48) * Math.PI) : 0;
    const ringOp = bFrac >= 0.54 && bFrac <= 0.96 ? Math.sin(((bFrac - 0.54) / 0.42) * Math.PI) * 0.72 : 0;

    for (let i = 0; i < state.lanes.length; i++) {
      const lane = state.lanes[i];
      const arr = lane.data;
      const n = arr.length;

      // 1. Scroll stems smoothly left (1 sample per beat)
      setAttr(lane.stemUI.shiftG, 'transform', `translate(${(-easeBeat * WIN_DX).toFixed(2)}, 0)`);
      if (lane.lastBaseIdx !== bIdx) {
        lane.lastBaseIdx = bIdx;
        for (let k = 0; k < 10; k++) {
          const sIdx = ((bIdx + k - 8) % n + n) % n;
          const v = arr[sIdx];
          const py = yForSample(lane.y0, v);
          const stemObj = lane.stemUI.stems[k];
          setAttr(stemObj.line, 'y2', py.toFixed(2));
          setAttr(stemObj.dot, 'cy', py.toFixed(2));
          setAttr(stemObj.dot, 'fill', v === 0 ? 'var(--sk-card)' : lane.color);
        }
      }

      // Live arrival ring on the newest sample seated at x=717 during dwell
      const newestIdx = ((activeSampleSlotIdx) % n + n) % n;
      const newestVal = arr[newestIdx];
      const newestY = yForSample(lane.y0, newestVal);
      setAttr(lane.stemUI.liveRing, 'cy', newestY.toFixed(2));
      setAttr(lane.stemUI.liveRing, 'opacity', ringOp.toFixed(2));

      // 2. Evaluate step choreography for this lane
      const ls = evalLaneState(lane, currentStep, localT);

      // 3. Update ratio guides inside window
      const g = lane.guides;
      if (ls.scanOp > 0.01) {
        setAttr(g.sweepBar, 'x', ls.scanX.toFixed(1));
        setAttr(g.sweepBar, 'opacity', ls.scanOp.toFixed(2));
      } else {
        setAttr(g.sweepBar, 'opacity', '0');
      }

      if (ls.guideOp > 0.01) {
        const numY = yForSample(lane.y0, ls.guideNum);
        const denY = yForSample(lane.y0, ls.guideDen);
        const denH = Math.max(0, lane.y0 - denY);
        setAttr(g.denBand, 'y', denY.toFixed(2));
        setAttr(g.denBand, 'height', denH.toFixed(2));
        setAttr(g.denBand, 'opacity', (ls.guideOp * 0.72).toFixed(2));
        setAttr(g.denLine, 'y1', denY.toFixed(2));
        setAttr(g.denLine, 'y2', denY.toFixed(2));
        setAttr(g.denLine, 'opacity', ls.guideOp.toFixed(2));
        setAttr(g.numLine, 'y1', numY.toFixed(2));
        setAttr(g.numLine, 'y2', numY.toFixed(2));
        setAttr(g.numLine, 'opacity', ls.guideOp.toFixed(2));
      } else {
        setAttr(g.denBand, 'opacity', '0');
        setAttr(g.denLine, 'opacity', '0');
        setAttr(g.numLine, 'opacity', '0');
      }

      // 4. Update earlier-position marks on the rail
      for (let m = 0; m < 3; m++) {
        setAttr(lane.marks[m].g, 'opacity', ls.markOps[m].toFixed(2));
      }

      // 5. Update traveling numerator/denominator pair and bulkhead gate slit
      if (ls.txActive && ls.txOp > 0.01) {
        const numH = Math.max(0, ls.txNum * Y_SCALE);
        const denH = Math.max(0, ls.txDen * Y_SCALE);
        setAttr(lane.tx.g, 'transform', `translate(${ls.txX.toFixed(1)}, ${lane.y0})`);
        setAttr(lane.tx.g, 'opacity', ls.txOp.toFixed(2));
        setAttr(lane.tx.numBar, 'y', (15 - numH).toFixed(2));
        setAttr(lane.tx.numBar, 'height', numH.toFixed(2));
        setAttr(lane.tx.denBar, 'y', (15 - denH).toFixed(2));
        setAttr(lane.tx.denBar, 'height', denH.toFixed(2));
      } else {
        setAttr(lane.tx.g, 'opacity', '0');
      }

      const gateLit = ls.txActive && ls.txOp > 0.08 && Math.abs(ls.txX - GATE_X) < 36;
      setAttr(lane.gate, 'fill', gateLit ? lane.soft : 'var(--sk-card)');
      setAttr(lane.gate, 'stroke', gateLit ? lane.color : 'var(--sk-navy)');

      // 6. Update trail, runner position, subtle signal-driven body bob, and readout
      const rxFixed = ls.rx.toFixed(1);
      setAttr(lane.trail, 'x2', rxFixed);
      setAttr(lane.runner, 'transform', `translate(${rxFixed}, ${lane.y0})`);

      const valNorm = newestVal / 4;
      const bobY = -Math.abs(valNorm) * (lane.id === 'b' ? 3.2 : 1.5) * kickEnv;
      const tiltDeg = valNorm * (lane.id === 'b' ? 3.4 : 1.6) * kickEnv;
      setAttr(lane.body, 'transform', `translate(0, ${bobY.toFixed(2)}) rotate(${tiltDeg.toFixed(2)})`);

      setText(lane.valText, ls.label);
      if (lane.valBox) {
        const sw = 3 + 2.5 * ls.flash;
        setAttr(lane.valBox, 'stroke-width', sw.toFixed(2));
      }
    }
  }

  function dispose() {
    state = null;
    currentStep = 0;
  }

  return { setup, step, draw, dispose };
})());
