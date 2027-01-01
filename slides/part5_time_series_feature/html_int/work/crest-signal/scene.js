(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const ID = 'crest-signal';

  // Exact plot geometry matching scene.svg.js
  const X0 = 276;
  const DX = 72;
  const Y_B_ZERO = 362;
  const Y_C_ZERO = 656;
  const Y_SCALE = 18; // 72 px for 4 m/s² -> 18 px per m/s²
  const SLOT_COUNT = 10; // 8 visible slots + 2 off-edge conveyor slots

  function xOf(index) {
    return X0 + index * DX;
  }

  function yB(val) {
    return Y_B_ZERO - val * Y_SCALE;
  }

  function yC(val) {
    return Y_C_ZERO - val * Y_SCALE;
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function easeOutCubic(u) {
    const t = clamp01(u);
    return 1 - Math.pow(1 - t, 3);
  }

  function easeInOutCubic(u) {
    const t = clamp01(u);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function createEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const key in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, key)) {
          el.setAttribute(key, String(attrs[key]));
        }
      }
    }
    return el;
  }

  function setAttrCached(cache, el, attr, value) {
    if (!el) return;
    const str = String(value);
    if (cache[attr] !== str) {
      cache[attr] = str;
      el.setAttribute(attr, str);
    }
  }

  function setTextCached(cache, key, el, value) {
    if (!el) return;
    const str = String(value);
    if (cache[key] !== str) {
      cache[key] = str;
      el.textContent = str;
    }
  }

  function computeStats(arr) {
    let peak = 0;
    let sumSq = 0;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      const av = Math.abs(v);
      if (av > peak) peak = av;
      sumSq += v * v;
    }
    const rms = arr.length > 0 ? Math.sqrt(sumSq / arr.length) : 0;
    const cf = rms > 0 ? peak / rms : 0;
    return { peak, rms, cf };
  }

  let state = null;

  function buildStems(container, yZero) {
    const items = [];
    for (let j = 0; j < SLOT_COUNT; j++) {
      const g = createEl('g', { opacity: '0' });
      const line = createEl('line', {
        x1: '0',
        y1: yZero,
        x2: '0',
        y2: yZero,
        stroke: 'var(--sk-blue-band)',
        'stroke-width': '5.5',
        'stroke-linecap': 'round',
      });
      const dot = createEl('circle', {
        cx: '0',
        cy: yZero,
        r: '8',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3',
      });
      g.appendChild(line);
      g.appendChild(dot);
      container.appendChild(g);
      items.push({
        g,
        line,
        dot,
        gCache: {},
        lineCache: {},
        dotCache: {},
      });
    }
    return items;
  }

  function updateStemSlot(slot, x, val, yZero, yFn, peakVal, visible, isCursorActive, highlightPeak) {
    if (!visible) {
      setAttrCached(slot.gCache, slot.g, 'opacity', '0');
      return;
    }
    const yVal = yFn(val);
    const isPeak = peakVal > 0 && Math.abs(Math.abs(val) - peakVal) < 1e-6;
    const isNonZero = Math.abs(val) > 1e-6;

    setAttrCached(slot.gCache, slot.g, 'opacity', '1');
    setAttrCached(slot.gCache, slot.g, 'transform', 'translate(' + x.toFixed(1) + ' 0)');
    setAttrCached(slot.lineCache, slot.line, 'y2', yVal.toFixed(1));
    setAttrCached(slot.dotCache, slot.dot, 'cy', yVal.toFixed(1));

    let lineStroke = 'var(--sk-blue-band)';
    let lineWidth = '5.5';
    let dotFill = isNonZero ? 'var(--sk-blue-mid)' : 'var(--sk-card)';
    let dotR = isNonZero ? '9' : '7.5';

    if (highlightPeak && isPeak) {
      lineStroke = 'var(--sk-accent)';
      dotFill = 'var(--sk-accent)';
      dotR = '9.5';
    }
    if (isCursorActive) {
      lineStroke = isNonZero ? 'var(--sk-accent)' : 'var(--sk-navy)';
      lineWidth = isNonZero ? '7' : '5.5';
      dotFill = isNonZero ? 'var(--sk-accent)' : 'var(--sk-pale-strong)';
      dotR = isNonZero ? '10' : '8.5';
    }

    setAttrCached(slot.lineCache, slot.line, 'stroke', lineStroke);
    setAttrCached(slot.lineCache, slot.line, 'stroke-width', lineWidth);
    setAttrCached(slot.dotCache, slot.dot, 'fill', dotFill);
    setAttrCached(slot.dotCache, slot.dot, 'r', dotR);
  }

  function updatePipe(pipeObj, progress, opacity) {
    if (!pipeObj || !pipeObj.el) return;
    const op = clamp01(opacity);
    setAttrCached(pipeObj.cache, pipeObj.el, 'opacity', op.toFixed(3));
    if (pipeObj.len > 0) {
      const p = clamp01(progress);
      setAttrCached(pipeObj.cache, pipeObj.el, 'stroke-dasharray', pipeObj.len.toFixed(1));
      setAttrCached(pipeObj.cache, pipeObj.el, 'stroke-dashoffset', (pipeObj.len * (1 - p)).toFixed(1));
    }
  }

  function updateBead(beadObj, pipeObj, u, opacity) {
    if (!beadObj || !beadObj.el || !pipeObj || !pipeObj.el) return;
    const op = clamp01(opacity);
    setAttrCached(beadObj.cache, beadObj.el, 'opacity', op.toFixed(3));
    if (op > 0.005 && pipeObj.points.length) {
      const index = clamp01(u) * (pipeObj.points.length - 1);
      const left = pipeObj.points[Math.floor(index)];
      const right = pipeObj.points[Math.ceil(index)];
      const mix = index % 1;
      setAttrCached(beadObj.cache, beadObj.el, 'cx', lerp(left.x, right.x, mix).toFixed(1));
      setAttrCached(beadObj.cache, beadObj.el, 'cy', lerp(left.y, right.y, mix).toFixed(1));
    }
  }

  function cursorSampleState(sweepProgress, arrB, arrC) {
    const n = arrB.length;
    const raw = clamp01(sweepProgress) * (n - 1);
    const idx = Math.min(n - 2, Math.floor(raw));
    const local = raw - idx;
    // Hold briefly on each sample (first 58% of slot), then glide briskly to next
    const moveT = local < 0.58 ? 0 : easeInOutCubic((local - 0.58) / 0.42);
    const pos = idx + moveT;
    const x = xOf(pos);
    const cyB = lerp(yB(arrB[idx]), yB(arrB[idx + 1]), moveT);
    const cyC = lerp(yC(arrC[idx]), yC(arrC[idx + 1]), moveT);
    const activeIdx = moveT < 0.5 ? idx : idx + 1;
    return { x, cyB, cyC, activeIdx };
  }

  Scene.register(ID, {
    setup(api) {
      const root = api && api.slide;
      if (!root) return;

      const q = (suffix) => root.querySelector('#' + ID + '-' + suffix);

      // Data strictly from Signals; no invented fallback if Signals is absent
      if (typeof Signals === 'undefined' || !Signals || !Array.isArray(Signals.B) || Signals.B.length === 0) {
        state = { ready: false, currentStep: 1 };
        return;
      }

      if (!Array.isArray(Signals.C) || Signals.C.length !== Signals.B.length) {
        throw new Error('crest-signal requires the shared C record');
      }
      const sigB = Signals.B.slice();
      const sigC = Signals.C.slice();

      const statsB = computeStats(sigB);
      const statsC = computeStats(sigC);

      const bLanes = q('b-lanes');
      const cLanes = q('c-lanes');
      const indexTicks = q('index-ticks');
      const bStemsGroup = q('b-stems');
      const cStemsGroup = q('c-stems');

      if (bLanes) bLanes.replaceChildren();
      if (cLanes) cLanes.replaceChildren();
      if (indexTicks) indexTicks.replaceChildren();
      if (bStemsGroup) bStemsGroup.replaceChildren();
      if (cStemsGroup) cStemsGroup.replaceChildren();

      // Build vertical sample lane guides and shared sample index ticks (1..8)
      const n = sigB.length;
      for (let i = 0; i < n; i++) {
        const x = xOf(i);
        if (bLanes) {
          bLanes.appendChild(createEl('line', {
            x1: x,
            y1: 286,
            x2: x,
            y2: 438,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': '1.5',
            'stroke-dasharray': '4 6',
            opacity: '0.75',
          }));
        }
        if (cLanes) {
          cLanes.appendChild(createEl('line', {
            x1: x,
            y1: 580,
            x2: x,
            y2: 732,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': '1.5',
            'stroke-dasharray': '4 6',
            opacity: '0.75',
          }));
        }
        if (indexTicks) {
          indexTicks.appendChild(createEl('line', {
            x1: x,
            y1: 454,
            x2: x,
            y2: 466,
            stroke: 'var(--sk-blue-line)',
            'stroke-width': '3',
            'stroke-linecap': 'round',
          }));
          const txt = createEl('text', {
            x: x,
            y: 504,
            'text-anchor': 'middle',
            'font-family': 'inherit',
            'font-weight': '650',
            'font-size': '40',
            fill: 'var(--sk-navy)',
          });
          txt.textContent = String(i + 1);
          indexTicks.appendChild(txt);
        }
      }

      // Align guide lines and vertical height spans strictly from computed peak and RMS
      const bPeakY = yB(statsB.peak);
      const bRmsY = yB(statsB.rms);
      const cPeakY = yC(statsC.peak);
      const cRmsY = yC(statsC.rms);

      const bPeakLine = q('b-peak-line');
      const bRmsLine = q('b-rms-line');
      const bPeakSpan = q('b-peak-span');
      const bRmsSpan = q('b-rms-span');
      const cPeakLine = q('c-peak-line');
      const cRmsLine = q('c-rms-line');
      const cPeakSpan = q('c-peak-span');
      const cRmsSpan = q('c-rms-span');

      if (bPeakLine) { bPeakLine.setAttribute('y1', bPeakY); bPeakLine.setAttribute('y2', bPeakY); }
      if (bRmsLine) { bRmsLine.setAttribute('y1', bRmsY); bRmsLine.setAttribute('y2', bRmsY); }
      if (bPeakSpan) { bPeakSpan.setAttribute('d', 'M816 ' + Y_B_ZERO + ' V' + bPeakY + ' M810 ' + bPeakY + ' H822'); }
      if (bRmsSpan) { bRmsSpan.setAttribute('d', 'M800 ' + Y_B_ZERO + ' V' + bRmsY + ' M794 ' + bRmsY + ' H806'); }

      if (cPeakLine) { cPeakLine.setAttribute('y1', cPeakY); cPeakLine.setAttribute('y2', cPeakY); }
      if (cRmsLine) { cRmsLine.setAttribute('y1', cRmsY); cRmsLine.setAttribute('y2', cRmsY); }
      if (cPeakSpan) { cPeakSpan.setAttribute('d', 'M816 ' + Y_C_ZERO + ' V' + cPeakY + ' M810 ' + cPeakY + ' H822'); }
      if (cRmsSpan) { cRmsSpan.setAttribute('d', 'M800 ' + Y_C_ZERO + ' V' + cRmsY + ' M794 ' + cRmsY + ' H806'); }

      // Measure conduit paths once
      const makePipe = (suffix) => {
        const el = q(suffix);
        const len = el && typeof el.getTotalLength === 'function' ? el.getTotalLength() : 0;
        // Cache samples once so a live frame never queries SVG path geometry.
        const segments = Math.ceil(len / 3);
        const points = segments
          ? Array.from({ length: segments + 1 }, (_, i) => el.getPointAtLength(len * i / segments))
          : [];
        return { el, len, points, cache: {} };
      };

      const makeBead = (suffix) => ({ el: q(suffix), cache: {} });

      state = {
        ready: true,
        currentStep: 1,
        sigB,
        sigC,
        statsB,
        statsC,
        bStems: bStemsGroup ? buildStems(bStemsGroup, Y_B_ZERO) : [],
        cStems: cStemsGroup ? buildStems(cStemsGroup, Y_C_ZERO) : [],
        guides: {
          bPeakLine: { el: bPeakLine, cache: {} },
          bRmsLine: { el: bRmsLine, cache: {} },
          bPeakSpan: { el: bPeakSpan, cache: {} },
          bRmsSpan: { el: bRmsSpan, cache: {} },
          cPeakLine: { el: cPeakLine, cache: {} },
          cRmsLine: { el: cRmsLine, cache: {} },
          cPeakSpan: { el: cPeakSpan, cache: {} },
          cRmsSpan: { el: cRmsSpan, cache: {} },
        },
        cursors: {
          b: { el: q('cursor-b'), cache: {} },
          bDot: { el: q('cursor-b-dot'), cache: {} },
          c: { el: q('cursor-c'), cache: {} },
          cDot: { el: q('cursor-c-dot'), cache: {} },
          bridge: { el: q('cursor-bridge'), cache: {} },
        },
        pipes: {
          bPeak: makePipe('pipe-b-peak'),
          bRms: makePipe('pipe-b-rms'),
          cPeak: makePipe('pipe-c-peak'),
          cRms: makePipe('pipe-c-rms'),
        },
        beads: {
          bPeak: makeBead('bead-b-peak'),
          bRms: makeBead('bead-b-rms'),
          cPeak: makeBead('bead-c-peak'),
          cRms: makeBead('bead-c-rms'),
        },
        readouts: {
          bBay: { el: q('b-bay'), cache: {} },
          cBay: { el: q('c-bay'), cache: {} },
          eqPill: { el: q('eq-pill'), cache: {} },
          eqSym: { el: q('eq-sym'), cache: {} },
          bNum: q('b-num'),
          bDen: q('b-den'),
          bCf: q('b-cf'),
          cNum: q('c-num'),
          cDen: q('c-den'),
          cCf: q('c-cf'),
          textCache: {},
        },
      };
    },

    step(n) {
      if (!state) return;
      state.currentStep = n || 1;
    },

    draw(api, t) {
      if (!state || !state.ready) return;

      const step = state.currentStep || 1;
      const stepStart = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      const localT = Math.max(0, t - stepStart);
      const sigB = state.sigB;
      const sigC = state.sigC;
      const n = sigB.length;
      const statsB = state.statsB;
      const statsC = state.statsC;

      // Animated dash phase for live guide lines (subtle rightward flow toward exit ports)
      const dashOffset = -(t * 18) % 16;

      let guideOpacity = 0;
      let pipeProgress = 0;
      let pipeOpacity = 0;
      let beadU = 0;
      let beadOpacity = 0;
      let showNum = false;
      let showDen = false;
      let showCf = false;
      let eqLit = false;

      let cursorX = xOf(0);
      let cursorBy = yB(sigB[0]);
      let cursorCy = yC(sigC[0]);
      let cursorOpacity = 0.85;
      let activeSampleIdx = -1;
      let highlightPeaks = false;

      // Stem layout mode
      let stemMode = 'static'; // 'fill', 'static', 'conveyor'
      let fillU = n;
      let conveyorShift = 0;

      if (step === 1) {
        // Step 1: Feed left one stem per beat (starts with 1st sample visible immediately),
        // then Peak and RMS guides align at the completed windows.
        const fillDur = 2.3;
        if (localT < fillDur) {
          stemMode = 'fill';
          const beatProgress = (localT / fillDur) * (n - 1);
          const beatIdx = Math.floor(beatProgress);
          const beatFrac = easeOutCubic(beatProgress - beatIdx);
          fillU = 1 + beatIdx + beatFrac;
          guideOpacity = 0;
          cursorOpacity = 0.35;
        } else {
          stemMode = 'static';
          fillU = n;
          guideOpacity = easeOutCubic((localT - fillDur) / 0.85);
          highlightPeaks = guideOpacity > 0.4;
          cursorOpacity = 0.65;
        }

        // Follow the leading sample as both windows fill.
        cursorX = stemMode === 'fill' ? xOf(n - fillU) : xOf(0);
        cursorBy = yB(sigB[0]);
        cursorCy = yC(sigC[0]);
      } else if (step === 2) {
        // Step 2: Matched guide values flow into both fractions and return equal ratios
        // while the cursors cross their different shapes.
        stemMode = 'static';
        guideOpacity = 1;
        highlightPeaks = true;
        cursorOpacity = 1;

        const introDur = 1.8;
        if (localT < introDur) {
          const p = clamp01(localT / 1.35);
          pipeProgress = easeInOutCubic(p);
          pipeOpacity = clamp01(localT / 0.25);
          beadU = pipeProgress;
          beadOpacity = localT < 1.55 ? Math.sin(clamp01(localT / 1.55) * Math.PI) : 0;

          showNum = localT >= 1.05;
          showDen = localT >= 1.25;
          showCf = localT >= 1.48;
          eqLit = localT >= 1.6;

          cursorX = xOf(0);
          cursorBy = yB(sigB[0]);
          cursorCy = yC(sigC[0]);
        } else {
          pipeProgress = 1;
          pipeOpacity = 1;
          showNum = true;
          showDen = true;
          showCf = true;
          eqLit = true;

          // 7.2 s cycle: 4.0 s cursor scan + 0.5 s return + 2.7 s readable hold (>= 2.5 s)
          const cycle = 7.2;
          const phase = (localT - introDur) % cycle;

          if (phase < 4.0) {
            const cState = cursorSampleState(phase / 4.0, sigB, sigC);
            cursorX = cState.x;
            cursorBy = cState.cyB;
            cursorCy = cState.cyC;
            activeSampleIdx = cState.activeIdx;
          } else if (phase < 4.5) {
            const r = easeInOutCubic((phase - 4.0) / 0.5);
            cursorX = lerp(xOf(n - 1), xOf(0), r);
            cursorBy = lerp(yB(sigB[n - 1]), yB(sigB[0]), r);
            cursorCy = lerp(yC(sigC[n - 1]), yC(sigC[0]), r);
            activeSampleIdx = -1;
          } else {
            cursorX = xOf(0);
            cursorBy = yB(sigB[0]);
            cursorCy = yC(sigC[0]);
            activeSampleIdx = -1;
          }

          // Gentle periodic value-bead pulse along the conduits during the scan
          if (phase < 1.5) {
            beadU = easeInOutCubic(phase / 1.5);
            beadOpacity = Math.sin((phase / 1.5) * Math.PI);
          } else {
            beadOpacity = 0;
          }
        }
      } else {
        // Step 3: Records replay together (conveyor feed left one stem per beat),
        // then synchronized cursors sweep through the saved frames, followed by a 2.7 s hold.
        guideOpacity = 1;
        pipeProgress = 1;
        pipeOpacity = 1;
        showNum = true;
        showDen = true;
        showCf = true;
        eqLit = true;
        highlightPeaks = true;
        cursorOpacity = 1;

        const cycle = 8.4;
        const phase = localT % cycle;

        if (phase < 2.4) {
          // 8 beats × 0.30 s = 2.4 s full periodic replay back to exact slots 1..8
          stemMode = 'conveyor';
          const beatRaw = (phase / 2.4) * n;
          const beatK = Math.floor(beatRaw);
          const beatF = easeOutCubic(beatRaw - beatK);
          conveyorShift = beatK + beatF;

          // Cursor rests at sample 1 and tracks the passing waveform value smoothly
          const s0 = ((beatK) % n + n) % n;
          const s1 = ((beatK + 1) % n + n) % n;
          cursorX = xOf(0);
          cursorBy = lerp(yB(sigB[s0]), yB(sigB[s1]), beatF);
          cursorCy = lerp(yC(sigC[s0]), yC(sigC[s1]), beatF);
          activeSampleIdx = -1;
          beadOpacity = 0;
        } else if (phase < 5.2) {
          // 2.8 s synchronized cursor sweep across samples 1..8
          stemMode = 'static';
          const cState = cursorSampleState((phase - 2.4) / 2.8, sigB, sigC);
          cursorX = cState.x;
          cursorBy = cState.cyB;
          cursorCy = cState.cyC;
          activeSampleIdx = cState.activeIdx;

          // Value beads glide through conduits to reinforce invariant 4.00 / 2.00 = 2.00
          const bp = (phase - 2.4) / 1.4;
          if (bp <= 1) {
            beadU = easeInOutCubic(bp);
            beadOpacity = Math.sin(bp * Math.PI);
          } else {
            beadOpacity = 0;
          }
        } else if (phase < 5.7) {
          // 0.5 s smooth cursor return to sample 1
          stemMode = 'static';
          const r = easeInOutCubic((phase - 5.2) / 0.5);
          cursorX = lerp(xOf(n - 1), xOf(0), r);
          cursorBy = lerp(yB(sigB[n - 1]), yB(sigB[0]), r);
          cursorCy = lerp(yC(sigC[n - 1]), yC(sigC[0]), r);
          activeSampleIdx = -1;
          beadOpacity = 0;
        } else {
          // 2.7 s finished-state hold (>= 2.5 s)
          stemMode = 'static';
          cursorX = xOf(0);
          cursorBy = yB(sigB[0]);
          cursorCy = yC(sigC[0]);
          activeSampleIdx = -1;
          beadOpacity = 0;
        }
      }

      // 1. Update stems for Plot B and Plot C
      if (stemMode === 'conveyor') {
        const k = Math.floor(conveyorShift);
        const frac = conveyorShift - k;
        for (let j = 0; j < SLOT_COUNT; j++) {
          const x = X0 + (j - 1 - frac) * DX;
          const idx = ((j - 1 + k) % n + n) % n;
          updateStemSlot(state.bStems[j], x, sigB[idx], Y_B_ZERO, yB, statsB.peak, true, false, highlightPeaks);
          updateStemSlot(state.cStems[j], x, sigC[idx], Y_C_ZERO, yC, statsC.peak, true, false, highlightPeaks);
        }
      } else {
        for (let j = 0; j < SLOT_COUNT; j++) {
          if (j < n) {
            const x = stemMode === 'fill' ? xOf(n - 1) + (j + 1 - fillU) * DX : xOf(j);
            const isCursorOn = activeSampleIdx === j;
            updateStemSlot(state.bStems[j], x, sigB[j], Y_B_ZERO, yB, statsB.peak, true, isCursorOn, highlightPeaks);
            updateStemSlot(state.cStems[j], x, sigC[j], Y_C_ZERO, yC, statsC.peak, true, isCursorOn, highlightPeaks);
          } else {
            updateStemSlot(state.bStems[j], 0, 0, Y_B_ZERO, yB, statsB.peak, false, false, false);
            updateStemSlot(state.cStems[j], 0, 0, Y_C_ZERO, yC, statsC.peak, false, false, false);
          }
        }
      }

      // 2. Update Peak and RMS guides & height spans
      const g = state.guides;
      const gOpStr = guideOpacity.toFixed(3);
      const dashStr = dashOffset.toFixed(1);

      setAttrCached(g.bPeakLine.cache, g.bPeakLine.el, 'opacity', gOpStr);
      setAttrCached(g.bRmsLine.cache, g.bRmsLine.el, 'opacity', gOpStr);
      setAttrCached(g.bPeakSpan.cache, g.bPeakSpan.el, 'opacity', gOpStr);
      setAttrCached(g.bRmsSpan.cache, g.bRmsSpan.el, 'opacity', gOpStr);
      setAttrCached(g.cPeakLine.cache, g.cPeakLine.el, 'opacity', gOpStr);
      setAttrCached(g.cRmsLine.cache, g.cRmsLine.el, 'opacity', gOpStr);
      setAttrCached(g.cPeakSpan.cache, g.cPeakSpan.el, 'opacity', gOpStr);
      setAttrCached(g.cRmsSpan.cache, g.cRmsSpan.el, 'opacity', gOpStr);

      if (guideOpacity > 0.01) {
        setAttrCached(g.bPeakLine.cache, g.bPeakLine.el, 'stroke-dashoffset', dashStr);
        setAttrCached(g.bRmsLine.cache, g.bRmsLine.el, 'stroke-dashoffset', dashStr);
        setAttrCached(g.cPeakLine.cache, g.cPeakLine.el, 'stroke-dashoffset', dashStr);
        setAttrCached(g.cRmsLine.cache, g.cRmsLine.el, 'stroke-dashoffset', dashStr);
      }

      // 3. Update synchronized cursors and bridge
      const cur = state.cursors;
      const tx = 'translate(' + cursorX.toFixed(1) + ' 0)';
      const cOpStr = cursorOpacity.toFixed(3);

      setAttrCached(cur.b.cache, cur.b.el, 'transform', tx);
      setAttrCached(cur.b.cache, cur.b.el, 'opacity', cOpStr);
      setAttrCached(cur.bDot.cache, cur.bDot.el, 'cy', cursorBy.toFixed(1));

      setAttrCached(cur.c.cache, cur.c.el, 'transform', tx);
      setAttrCached(cur.c.cache, cur.c.el, 'opacity', cOpStr);
      setAttrCached(cur.cDot.cache, cur.cDot.el, 'cy', cursorCy.toFixed(1));

      setAttrCached(cur.bridge.cache, cur.bridge.el, 'transform', tx);
      setAttrCached(cur.bridge.cache, cur.bridge.el, 'opacity', cOpStr);

      // 4. Update sideways conduits and traveling beads
      updatePipe(state.pipes.bPeak, pipeProgress, pipeOpacity);
      updatePipe(state.pipes.bRms, pipeProgress, pipeOpacity);
      updatePipe(state.pipes.cPeak, pipeProgress, pipeOpacity);
      updatePipe(state.pipes.cRms, pipeProgress, pipeOpacity);

      updateBead(state.beads.bPeak, state.pipes.bPeak, beadU, beadOpacity);
      updateBead(state.beads.bRms, state.pipes.bRms, beadU, beadOpacity);
      updateBead(state.beads.cPeak, state.pipes.cPeak, beadU, beadOpacity);
      updateBead(state.beads.cRms, state.pipes.cRms, beadU, beadOpacity);

      // 5. Update twin fraction comparator readouts
      const ro = state.readouts;
      const tc = ro.textCache;
      setTextCached(tc, 'bNum', ro.bNum, showNum ? statsB.peak.toFixed(2) : '–');
      setTextCached(tc, 'bDen', ro.bDen, showDen ? statsB.rms.toFixed(2) : '–');
      setTextCached(tc, 'bCf', ro.bCf, showCf ? statsB.cf.toFixed(2) : '–');
      setTextCached(tc, 'cNum', ro.cNum, showNum ? statsC.peak.toFixed(2) : '–');
      setTextCached(tc, 'cDen', ro.cDen, showDen ? statsC.rms.toFixed(2) : '–');
      setTextCached(tc, 'cCf', ro.cCf, showCf ? statsC.cf.toFixed(2) : '–');
      setTextCached(tc, 'equality', ro.eqSym.el, eqLit ? '=' : '–');

      setAttrCached(ro.eqPill.cache, ro.eqPill.el, 'fill', eqLit ? 'var(--sk-accent-soft)' : 'var(--sk-card)');
      setAttrCached(ro.eqPill.cache, ro.eqPill.el, 'stroke', eqLit ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
      setAttrCached(ro.eqSym.cache, ro.eqSym.el, 'fill', eqLit ? 'var(--sk-accent)' : 'var(--sk-navy)');

      const bayStroke = showCf ? 'var(--sk-blue-mid)' : 'var(--sk-blue-line)';
      setAttrCached(ro.bBay.cache, ro.bBay.el, 'stroke', bayStroke);
      setAttrCached(ro.cBay.cache, ro.cBay.el, 'stroke', bayStroke);
    },

    dispose() {
      state = null;
    },
  });
})();
