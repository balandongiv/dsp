(function () {
  'use strict';

  const SLIDE_ID = 'impulse-definition';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Plot geometry matching scene.svg.js exactly
  const PLOT_LEFT = 232;
  const PLOT_RIGHT = 1424;
  const CLIP_LEFT = 234;
  const CLIP_RIGHT = 1426;
  const Y_ZERO = 606;
  const Y_TOP = 314;
  const Y_MAX_VAL = 4;
  const PX_PER_UNIT = (Y_ZERO - Y_TOP) / Y_MAX_VAL; // 73 px per m/s^2
  const DX = 148;                                   // (1198 - 606) / 4 = 148 px per sample
  const X_FIRST = 310;                              // slot 0 (sample 1); slot 2 = 606, slot 6 = 1198

  // Exact path geometry from #impulse-definition-flow-paths
  const PATH_PEAK = {
    p0: { x: 1424, y: 314 },
    p1: { x: 1492, y: 314 },
    p2: { x: 1498, y: 369 },
    p3: { x: 1564, y: 369 },
  };
  const PATH_MAV = {
    p0: { x: 1424, y: 533 },
    p1: { x: 1492, y: 533 },
    p2: { x: 1498, y: 475 },
    p3: { x: 1564, y: 475 },
  };
  const RETURN_X0 = 1560;
  const RETURN_X1 = 1044;
  const RETURN_Y = 422;

  // Cycle timing (seconds): both cycles sit inside 6-10 s with >= 2.5 s finished hold
  const CYCLE_1 = 9.8;
  const CYCLE_2 = 9.6;
  const BLEND_DUR = 0.55;

  // Module state kept across setup / step / draw / dispose
  let state = null;

  function xForSlot(slot) {
    return X_FIRST + slot * DX;
  }

  function yForMag(val) {
    return Y_ZERO - val * PX_PER_UNIT;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, p) {
    return a + (b - a) * p;
  }

  function wrapMod(v, m) {
    return ((v % m) + m) % m;
  }

  function easeOutCubic(p) {
    const q = 1 - clamp(p, 0, 1);
    return 1 - q * q * q;
  }

  function easeInOutCubic(p) {
    const c = clamp(p, 0, 1);
    return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
  }

  function fmt2(val) {
    return Number(val).toFixed(2);
  }

  function cubicBezier(curve, u) {
    const c = clamp(u, 0, 1);
    const m = 1 - c;
    const m2 = m * m;
    const c2 = c * c;
    return {
      x: m2 * m * curve.p0.x + 3 * m2 * c * curve.p1.x + 3 * m * c2 * curve.p2.x + c2 * c * curve.p3.x,
      y: m2 * m * curve.p0.y + 3 * m2 * c * curve.p1.y + 3 * m * c2 * curve.p2.y + c2 * c * curve.p3.y,
    };
  }

  function createSvgEl(tag, attrs, parent) {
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

  function stripIds(root) {
    root.removeAttribute('id');
    const nodes = root.querySelectorAll('[id]');
    for (let i = 0; i < nodes.length; i++) {
      nodes[i].removeAttribute('id');
    }
  }

  function parseTranslateSum(node, stopAt) {
    let tx = 0;
    let ty = 0;
    let cur = node;
    while (cur && cur !== stopAt && cur.getAttribute) {
      const tf = cur.getAttribute('transform');
      if (tf) {
        const re = /translate\(\s*([+-]?\d*\.?\d+)(?:[\s,]+([+-]?\d*\.?\d+))?\s*\)/g;
        let m;
        while ((m = re.exec(tf)) !== null) {
          tx += parseFloat(m[1]) || 0;
          ty += parseFloat(m[2]) || 0;
        }
      }
      cur = cur.parentNode;
    }
    return { tx, ty };
  }

  function setAttrCached(cache, key, el, attr, val) {
    const str = String(val);
    if (cache[key] !== str) {
      cache[key] = str;
      el.setAttribute(attr, str);
    }
  }

  function setTextCached(cache, key, el, str) {
    if (cache[key] !== str) {
      cache[key] = str;
      el.textContent = str;
    }
  }

  function isInsideAny(node, containers) {
    for (let i = 0; i < containers.length; i++) {
      if (containers[i] && containers[i].contains(node)) return true;
    }
    return false;
  }

  function findExistingReadouts(svg, excludedContainers) {
    const result = {
      fracPeakEl: null,
      fracPeakPos: null,
      fracMavEl: null,
      fracMavPos: null,
      resultTextEl: null,
      resultTextPos: null,
    };
    const texts = svg.querySelectorAll('text');
    const numericOrDash = /^[–\-—\d.]+$/;

    for (let i = 0; i < texts.length; i++) {
      const tEl = texts[i];
      if (isInsideAny(tEl, excludedContainers)) continue;
      const content = (tEl.textContent || '').trim();
      if (content !== '' && !numericOrDash.test(content)) continue;

      const lx = parseFloat(tEl.getAttribute('x')) || 0;
      const ly = parseFloat(tEl.getAttribute('y')) || 0;
      const off = parseTranslateSum(tEl, svg);
      const px = lx + off.tx;
      const py = ly + off.ty;

      if (px >= 1520 && px <= 1850) {
        if (py >= 310 && py < 415 && !result.fracPeakEl) {
          result.fracPeakEl = tEl;
          result.fracPeakPos = { x: lx, y: ly };
        } else if (py >= 435 && py <= 548 && !result.fracMavEl) {
          result.fracMavEl = tEl;
          result.fracMavPos = { x: lx, y: ly };
        }
      } else if (px >= 715 && px <= 990 && py >= 320 && py <= 525 && !result.resultTextEl) {
        result.resultTextEl = tEl;
        result.resultTextPos = { x: lx, y: ly };
      }
    }
    return result;
  }

  function buildChip(parent, strokeVar, fillVar, textStr) {
    const g = createSvgEl('g', { opacity: '0', 'pointer-events': 'none' }, parent);
    createSvgEl(
      'rect',
      {
        x: '-62',
        y: '-26',
        width: '124',
        height: '52',
        rx: '14',
        fill: fillVar,
        stroke: strokeVar,
        'stroke-width': '3.5',
      },
      g
    );
    const txt = createSvgEl(
      'text',
      {
        x: '0',
        y: '14',
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': '48',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      },
      g
    );
    txt.textContent = textStr;
    return { g, txt };
  }

  function buildRipples(parent) {
    const layerA = createSvgEl('g', {}, parent);
    const layerB = createSvgEl('g', {}, parent);

    // Repeat seamlessly across 320 px horizontal tile
    const tileW = 320;
    const count = 8;
    for (let i = -1; i < count; i++) {
      const bx = i * tileW;
      // Upper calm wavelets
      createSvgEl(
        'path',
        {
          d: `M ${bx + 24} 556 Q ${bx + 54} 551 ${bx + 84} 556 T ${bx + 144} 556`,
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': '2.4',
          'stroke-linecap': 'round',
          opacity: '0.52',
        },
        layerA
      );
      createSvgEl(
        'path',
        {
          d: `M ${bx + 196} 562 Q ${bx + 218} 558 ${bx + 240} 562`,
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': '2',
          'stroke-linecap': 'round',
          opacity: '0.38',
        },
        layerA
      );
      // Lower slower wavelets
      createSvgEl(
        'path',
        {
          d: `M ${bx + 92} 584 Q ${bx + 122} 580 ${bx + 152} 584 T ${bx + 212} 584`,
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': '2.2',
          'stroke-linecap': 'round',
          opacity: '0.40',
        },
        layerB
      );
      // Right-hand deeper trench ripples
      if (bx > 1200) {
        createSvgEl(
          'path',
          {
            d: `M ${bx + 40} 648 Q ${bx + 76} 643 ${bx + 112} 648 T ${bx + 184} 648`,
            fill: 'none',
            stroke: 'var(--sk-blue-line)',
            'stroke-width': '2.2',
            'stroke-linecap': 'round',
            opacity: '0.32',
          },
          layerB
        );
      }
    }
    return { layerA, layerB, tileW };
  }

  function buildLayer4Fallback(layersGroup) {
    const g = createSvgEl('g', { id: `${SLIDE_ID}-layer-4` }, layersGroup);
    createSvgEl(
      'rect',
      {
        x: '648',
        y: '314',
        width: '72',
        height: '73',
        rx: '6',
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '3',
      },
      g
    );
    createSvgEl(
      'path',
      {
        d: 'M 656 325 Q 670 322 684 325 T 712 325',
        fill: 'none',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2',
        'stroke-linecap': 'round',
      },
      g
    );
    createSvgEl(
      'path',
      {
        d: 'M 656 376 Q 670 373 684 376 T 712 376',
        fill: 'none',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2',
        'stroke-linecap': 'round',
      },
      g
    );
    const txt = createSvgEl(
      'text',
      {
        x: '684',
        y: '365',
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': '40',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      },
      g
    );
    txt.textContent = '4';
    return g;
  }

  function buildFractionFallback(parent) {
    const g = createSvgEl('g', {}, parent);
    createSvgEl(
      'rect',
      {
        x: '1572',
        y: '322',
        width: '168',
        height: '202',
        rx: '16',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3',
      },
      g
    );
    const numEl = createSvgEl(
      'text',
      {
        x: '1656',
        y: '389',
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': '56',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      },
      g
    );
    numEl.textContent = '–';

    createSvgEl(
      'line',
      {
        x1: '1596',
        y1: '422',
        x2: '1716',
        y2: '422',
        stroke: 'var(--sk-navy)',
        'stroke-width': '4.5',
        'stroke-linecap': 'round',
      },
      g
    );

    const denEl = createSvgEl(
      'text',
      {
        x: '1656',
        y: '492',
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': '56',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      },
      g
    );
    denEl.textContent = '–';

    return {
      g,
      numEl,
      numPos: { x: 1656, y: 389 },
      denEl,
      denPos: { x: 1656, y: 492 },
    };
  }

  function buildResultFallback(parent) {
    const g = createSvgEl('g', {}, parent);
    createSvgEl(
      'rect',
      {
        x: '754',
        y: '378',
        width: '192',
        height: '88',
        rx: '16',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3.5',
      },
      g
    );
    const valEl = createSvgEl(
      'text',
      {
        x: '850',
        y: '444',
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': '64',
        'font-weight': '650',
        fill: 'var(--sk-navy)',
      },
      g
    );
    valEl.textContent = '–';
    return { g, valEl, valPos: { x: 850, y: 444 } };
  }

  function computePopScale(age) {
    if (age < 0 || age > 0.36) return 1;
    const p = age / 0.36;
    return 1 + 0.14 * Math.sin(Math.PI * p) * (1 - p * 0.4);
  }

  function evalStep1(tLocal, s) {
    const pass = Math.floor(tLocal / CYCLE_1);
    const u = wrapMod(tLocal, CYCLE_1);
    const allowWrap = pass > 0 || u >= 1.4;

    // C1-continuous shift: 8.00..9.80 ends at -5.0 beats/s; 0.00..1.40 starts at -5.0 beats/s
    let shift = 0;
    if (u < 1.4) {
      const q = u / 1.4;
      shift = 3.5 * (1 - q) * (1 - q);
    } else if (u >= 8.0) {
      const p = (u - 8.0) / 1.8;
      shift = -4.5 * p * p;
    }

    // Sea level rises from first peak's contribution (peakVal / N) to full frame MAV when second tower enters (~0.47 s)
    let mavLevel = s.mavVal;
    if (u < 0.47) {
      mavLevel = s.partialMav;
    } else if (u < 1.25) {
      mavLevel = lerp(s.partialMav, s.mavVal, easeInOutCubic((u - 0.47) / 0.78));
    } else if (u >= 8.2) {
      mavLevel = lerp(s.mavVal, s.partialMav, easeInOutCubic((u - 8.2) / 1.55));
    }

    // Peak guide line draws cleanly outward from the settled orange lighthouse cupola at x = 606
    let peakX1 = PLOT_LEFT;
    let peakX2 = PLOT_RIGHT;
    let peakOp = 1;
    if (u < 1.4) {
      const ox = xForSlot(s.peakIdx) + shift * DX;
      peakX1 = clamp(ox - 24, PLOT_LEFT, PLOT_RIGHT);
      peakX2 = clamp(ox + 24, PLOT_LEFT, PLOT_RIGHT);
      peakOp = 0.65;
    } else if (u < 1.95) {
      const e = easeOutCubic((u - 1.4) / 0.55);
      const ox = xForSlot(s.peakIdx);
      peakX1 = lerp(ox - 24, PLOT_LEFT, e);
      peakX2 = lerp(ox + 24, PLOT_RIGHT, e);
      peakOp = lerp(0.65, 1, e);
    } else if (u >= 8.0) {
      peakOp = 1 - clamp((u - 8.0) / 0.4, 0, 1);
    }

    // Peak label rests cleanly at x = 606 once orange tower arrives
    let peakLabelOp = 0;
    if (u >= 1.25 && u < 1.7) {
      peakLabelOp = easeOutCubic((u - 1.25) / 0.45);
    } else if (u >= 1.7 && u < 8.0) {
      peakLabelOp = 1;
    } else if (u >= 8.0 && u < 8.35) {
      peakLabelOp = 1 - (u - 8.0) / 0.35;
    }

    // Travelling peak & MAV chips along Bezier paths to fraction
    let peakChip = null;
    if (u >= 1.95 && u <= 2.85) {
      const p = (u - 1.95) / 0.9;
      peakChip = {
        pos: cubicBezier(PATH_PEAK, easeInOutCubic(p)),
        op: p < 0.14 ? p / 0.14 : p > 0.86 ? (1 - p) / 0.14 : 1,
        sc: p < 0.2 ? lerp(0.84, 1, p / 0.2) : p > 0.8 ? lerp(1, 0.84, (p - 0.8) / 0.2) : 1,
      };
    }

    let mavChip = null;
    if (u >= 2.1 && u <= 3.0) {
      const p = (u - 2.1) / 0.9;
      mavChip = {
        pos: cubicBezier(PATH_MAV, easeInOutCubic(p)),
        op: p < 0.14 ? p / 0.14 : p > 0.86 ? (1 - p) / 0.14 : 1,
        sc: p < 0.2 ? lerp(0.84, 1, p / 0.2) : p > 0.8 ? lerp(1, 0.84, (p - 0.8) / 0.2) : 1,
      };
    }

    // Ratio chip returns left along #impulse-definition-path-return to beside B
    let retChip = null;
    if (u >= 3.05 && u <= 3.8) {
      const p = (u - 3.05) / 0.75;
      const e = easeInOutCubic(p);
      retChip = {
        pos: { x: lerp(RETURN_X0, RETURN_X1, e), y: RETURN_Y },
        op: p < 0.15 ? p / 0.15 : p > 0.85 ? (1 - p) / 0.15 : 1,
        sc: p < 0.2 ? lerp(0.84, 1, p / 0.2) : p > 0.8 ? lerp(1, 0.84, (p - 0.8) / 0.2) : 1,
      };
    }

    // Readouts stay "–" until calculated; smoothly fade back to "–" during reset wrap
    const showPeakVal = u >= 2.85 && u < 8.28;
    const showMavVal = u >= 3.0 && u < 8.28;
    const showRatioVal = u >= 3.8 && u < 8.28;

    let readoutFade = 1;
    if (u >= 8.0 && u < 8.28) {
      readoutFade = 1 - (u - 8.0) / 0.28;
    } else if (u >= 8.28 && u < 8.55) {
      readoutFade = (u - 8.28) / 0.27;
    }

    // Four water layers climb sequentially 1 -> 2 -> 3 -> 4 (3.85..5.25 s; hold 5.25..8.00 s = 2.75 s)
    const layersP = [0, 0, 0, 0];
    let layersFade = 1;
    if (u >= 8.0) {
      layersFade = 1 - clamp((u - 8.0) / 0.35, 0, 1);
      for (let i = 0; i < 4; i++) layersP[i] = 1;
    } else {
      for (let i = 0; i < 4; i++) {
        const start = 3.85 + i * 0.35;
        layersP[i] = easeOutCubic((u - start) / 0.35);
      }
    }

    return {
      shift,
      allowWrap,
      mavLevel,
      mavPulse: 0,
      peakX1,
      peakX2,
      peakOp,
      peakLabelOp,
      peakChip,
      mavChip,
      retChip,
      showPeakVal,
      showMavVal,
      showRatioVal,
      readoutFade,
      peakPop: computePopScale(u - 2.85),
      mavPop: computePopScale(u - 3.0),
      ratioPop: computePopScale(u - 3.8),
      layersP,
      layersFade,
      dashSpeedPeak: u >= 1.9 && u <= 3.0 ? 52 : 12,
      dashSpeedMav: u >= 2.05 && u <= 3.15 ? 52 : 12,
      dashSpeedRet: u >= 3.0 && u <= 3.9 ? 62 : 12,
    };
  }

  function evalStep2(tLocal, s) {
    const u = wrapMod(tLocal, CYCLE_2);
    const frameSpan = s.N * DX;

    // 0.0..4.0 s: full 8-sample cyclic stream sweep, one stem per 0.50 s beat
    let shift = 0;
    let mavPulse = 0;
    if (u < 4.0) {
      const beatIdx = Math.floor(u / 0.5);
      const beatFrac = u / 0.5 - beatIdx;
      shift = -(beatIdx + 0.5 - 0.5 * Math.cos(Math.PI * beatFrac));
      const pulse = Math.sin(Math.PI * beatFrac);
      mavPulse = pulse * pulse;
    }

    // Complete-frame MAV holds constant at 1.00 across every beat
    const mavLevel = s.mavVal;

    // Peak line holds full width; subtle highlight as each peak crosses hero x = 606
    const rawPeakX = wrapMod(xForSlot(s.peakIdx) + shift * DX - 84, frameSpan) + 84;
    const peakDist = Math.abs(rawPeakX - xForSlot(s.peakIdx));
    let peakLabelOp = 1;
    if (u < 4.0) {
      peakLabelOp = peakDist < 120 ? 1 - peakDist / 120 : 0;
    }

    // Travelling connection beads during sweep & confirmation
    let peakChip = null;
    if (u >= 1.75 && u <= 2.65) {
      const p = (u - 1.75) / 0.9;
      peakChip = {
        pos: cubicBezier(PATH_PEAK, easeInOutCubic(p)),
        op: p < 0.14 ? p / 0.14 : p > 0.86 ? (1 - p) / 0.14 : 1,
        sc: p < 0.2 ? lerp(0.84, 1, p / 0.2) : p > 0.8 ? lerp(1, 0.84, (p - 0.8) / 0.2) : 1,
      };
    }

    let mavChip = null;
    if (u >= 1.9 && u <= 2.8) {
      const p = (u - 1.9) / 0.9;
      mavChip = {
        pos: cubicBezier(PATH_MAV, easeInOutCubic(p)),
        op: p < 0.14 ? p / 0.14 : p > 0.86 ? (1 - p) / 0.14 : 1,
        sc: p < 0.2 ? lerp(0.84, 1, p / 0.2) : p > 0.8 ? lerp(1, 0.84, (p - 0.8) / 0.2) : 1,
      };
    }

    let retChip = null;
    if (u >= 3.95 && u <= 4.6) {
      const p = (u - 3.95) / 0.65;
      const e = easeInOutCubic(p);
      retChip = {
        pos: { x: lerp(RETURN_X0, RETURN_X1, e), y: RETURN_Y },
        op: p < 0.15 ? p / 0.15 : p > 0.85 ? (1 - p) / 0.15 : 1,
        sc: p < 0.2 ? lerp(0.84, 1, p / 0.2) : p > 0.8 ? lerp(1, 0.84, (p - 0.8) / 0.2) : 1,
      };
    }

    // Water layers climb back up once orange lighthouse returns to x = 606 (hold 5.45..9.05 s = 3.60 s)
    const layersP = [0, 0, 0, 0];
    let layersFade = 1;
    if (u < 4.05) {
      layersFade = 0;
    } else if (u >= 9.05) {
      layersFade = 1 - clamp((u - 9.05) / 0.55, 0, 1);
      for (let i = 0; i < 4; i++) layersP[i] = 1;
    } else {
      for (let i = 0; i < 4; i++) {
        const start = 4.05 + i * 0.35;
        layersP[i] = easeOutCubic((u - start) / 0.35);
      }
    }

    return {
      shift,
      allowWrap: true,
      mavLevel,
      mavPulse,
      peakX1: PLOT_LEFT,
      peakX2: PLOT_RIGHT,
      peakOp: 1,
      peakLabelOp,
      peakChip,
      mavChip,
      retChip,
      showPeakVal: true,
      showMavVal: true,
      showRatioVal: true,
      readoutFade: 1,
      peakPop: computePopScale(u - 2.65),
      mavPop: computePopScale(u - 2.8),
      ratioPop: computePopScale(u - 4.6),
      layersP,
      layersFade,
      dashSpeedPeak: u >= 1.7 && u <= 2.7 ? 52 : 16,
      dashSpeedMav: u >= 1.85 && u <= 2.85 ? 52 : 16,
      dashSpeedRet: u >= 3.9 && u <= 4.7 ? 62 : 16,
    };
  }

  function applyChip(cache, key, chip, info) {
    if (!info) {
      setAttrCached(cache, `${key}-op`, chip.g, 'opacity', '0');
      return;
    }
    setAttrCached(
      cache,
      `${key}-tf`,
      chip.g,
      'transform',
      `translate(${info.pos.x.toFixed(1)} ${info.pos.y.toFixed(1)}) scale(${info.sc.toFixed(3)})`
    );
    setAttrCached(cache, `${key}-op`, chip.g, 'opacity', info.op.toFixed(3));
  }

  function applyPopText(cache, key, el, basePos, text, opacity, scale) {
    if (!el) return;
    setTextCached(cache, `${key}-txt`, el, text);
    setAttrCached(cache, `${key}-op`, el, 'opacity', opacity.toFixed(3));
    if (Math.abs(scale - 1) > 0.002) {
      const cx = basePos.x;
      const cy = basePos.y - 18;
      setAttrCached(
        cache,
        `${key}-tf`,
        el,
        'transform',
        `translate(${cx.toFixed(1)} ${cy.toFixed(1)}) scale(${scale.toFixed(3)}) translate(${(-cx).toFixed(1)} ${(-cy).toFixed(1)})`
      );
    } else {
      setAttrCached(cache, `${key}-tf`, el, 'transform', '');
    }
  }

  function positionTowerPair(cache, key, mainEl, cloneEl, shMainEl, shCloneEl, slotIdx, shiftPx, allowWrap, frameSpan) {
    const rawX = xForSlot(slotIdx) + shiftPx;
    const xMain = allowWrap ? wrapMod(rawX - 84, frameSpan) + 84 : rawX;
    const mainVis = xMain >= 84 && xMain <= 1576;

    if (mainVis) {
      setAttrCached(cache, `${key}-mdisp`, mainEl, 'display', 'inline');
      setAttrCached(cache, `${key}-mtf`, mainEl, 'transform', `translate(${xMain.toFixed(1)} 0)`);
      if (shMainEl) {
        setAttrCached(cache, `${key}-sdisp`, shMainEl, 'display', 'inline');
        setAttrCached(cache, `${key}-scx`, shMainEl, 'cx', xMain.toFixed(1));
      }
    } else {
      setAttrCached(cache, `${key}-mdisp`, mainEl, 'display', 'none');
      if (shMainEl) setAttrCached(cache, `${key}-sdisp`, shMainEl, 'display', 'none');
    }

    if (cloneEl) {
      const xTwin = xMain + frameSpan;
      const twinVis = allowWrap && xTwin >= 84 && xTwin <= 1576;
      if (twinVis) {
        setAttrCached(cache, `${key}-cdisp`, cloneEl, 'display', 'inline');
        setAttrCached(cache, `${key}-ctf`, cloneEl, 'transform', `translate(${xTwin.toFixed(1)} 0)`);
        if (shCloneEl) {
          setAttrCached(cache, `${key}-csdisp`, shCloneEl, 'display', 'inline');
          setAttrCached(cache, `${key}-cscx`, shCloneEl, 'cx', xTwin.toFixed(1));
        }
      } else {
        setAttrCached(cache, `${key}-cdisp`, cloneEl, 'display', 'none');
        if (shCloneEl) setAttrCached(cache, `${key}-csdisp`, shCloneEl, 'display', 'none');
      }
    }
  }

  Scene.register(SLIDE_ID, {
    setup(api) {
      this.dispose();

      if (typeof Signals === 'undefined' || !Array.isArray(Signals.B) || Signals.B.length === 0) {
        return;
      }

      const root = api && api.slide ? api.slide : document;
      const svg = root.querySelector(`#${SLIDE_ID}-art`);
      if (!svg) return;

      const rawB = Signals.B;
      const N = rawB.length;
      const absB = new Array(N);
      let peakIdx = 0;
      let peakVal = 0;
      let absSum = 0;
      for (let i = 0; i < N; i++) {
        const a = Math.abs(rawB[i]);
        absB[i] = a;
        absSum += a;
        if (a > peakVal) {
          peakVal = a;
          peakIdx = i;
        }
      }
      let secondIdx = -1;
      let secondVal = 0;
      for (let i = 0; i < N; i++) {
        if (i !== peakIdx && absB[i] > secondVal) {
          secondVal = absB[i];
          secondIdx = i;
        }
      }
      const mavVal = absSum / N;
      const ratioVal = mavVal > 0 ? peakVal / mavVal : 0;
      const partialMav = peakVal / N;

      const createdNodes = [];
      const track = (node) => {
        createdNodes.push(node);
        return node;
      };

      const cloud1 = svg.querySelector(`#${SLIDE_ID}-cloud-1`);
      const cloud2 = svg.querySelector(`#${SLIDE_ID}-cloud-2`);
      const cloud3 = svg.querySelector(`#${SLIDE_ID}-cloud-3`);

      const seaBack = svg.querySelector(`#${SLIDE_ID}-sea-back`);
      const seaBackRect = seaBack ? seaBack.querySelector('rect') : null;
      const seaBackRightPath = seaBack ? seaBack.querySelector('path') : null;

      const seaFront = svg.querySelector(`#${SLIDE_ID}-sea-front`);
      const seaFrontRect = seaFront ? seaFront.querySelector('rect') : null;
      const mavLineLeft = svg.querySelector(`#${SLIDE_ID}-mav-line-left`);
      const mavLine = svg.querySelector(`#${SLIDE_ID}-mav-line`);
      const mavLineRight = svg.querySelector(`#${SLIDE_ID}-mav-line-right`);

      const waveRipplesGroup = svg.querySelector(`#${SLIDE_ID}-wave-ripples`);
      const ripples = waveRipplesGroup ? buildRipples(waveRipplesGroup) : null;
      if (ripples) {
        track(ripples.layerA);
        track(ripples.layerB);
      }

      const pathPeak = svg.querySelector(`#${SLIDE_ID}-path-peak`);
      const pathMav = svg.querySelector(`#${SLIDE_ID}-path-mav`);
      const pathReturn = svg.querySelector(`#${SLIDE_ID}-path-return`);

      const peakGuide = svg.querySelector(`#${SLIDE_ID}-peak-guide`);
      const peakGuideLine = peakGuide ? peakGuide.querySelector('line') : null;
      const peakLabel = svg.querySelector(`#${SLIDE_ID}-peak-label`);
      const mavLabel = svg.querySelector(`#${SLIDE_ID}-mav-label`);

      const towerPeak = svg.querySelector(`#${SLIDE_ID}-tower-peak`);
      const towerSecond = svg.querySelector(`#${SLIDE_ID}-tower-second`);
      const shadowPeak = svg.querySelector(`#${SLIDE_ID}-shadow-peak`);
      const shadowSecond = svg.querySelector(`#${SLIDE_ID}-shadow-second`);
      const beamMain = svg.querySelector(`#${SLIDE_ID}-beam`);
      const streamExtra = svg.querySelector(`#${SLIDE_ID}-stream-extra`);

      let peakClone = null;
      let secondClone = null;
      let shadowPeakClone = null;
      let shadowSecondClone = null;
      let beamClone = null;

      if (streamExtra) {
        if (shadowPeak) {
          shadowPeakClone = track(shadowPeak.cloneNode(true));
          stripIds(shadowPeakClone);
          shadowPeakClone.setAttribute('display', 'none');
          streamExtra.appendChild(shadowPeakClone);
        }
        if (shadowSecond) {
          shadowSecondClone = track(shadowSecond.cloneNode(true));
          stripIds(shadowSecondClone);
          shadowSecondClone.setAttribute('display', 'none');
          streamExtra.appendChild(shadowSecondClone);
        }
        if (towerPeak) {
          peakClone = track(towerPeak.cloneNode(true));
          beamClone = peakClone.querySelector(`#${SLIDE_ID}-beam`);
          stripIds(peakClone);
          peakClone.setAttribute('display', 'none');
          streamExtra.appendChild(peakClone);
        }
        if (towerSecond) {
          secondClone = track(towerSecond.cloneNode(true));
          stripIds(secondClone);
          secondClone.setAttribute('display', 'none');
          streamExtra.appendChild(secondClone);
        }
      }

      // Build repeated zero-value seabed markers from Signals.B
      const zeroStemsGroup = svg.querySelector(`#${SLIDE_ID}-zero-stems`);
      const zeroItems = [];
      if (zeroStemsGroup) {
        for (let i = 0; i < N; i++) {
          if (absB[i] === 0) {
            for (let copy = 0; copy < 2; copy++) {
              const zg = track(createSvgEl('g', {}, zeroStemsGroup));
              createSvgEl(
                'circle',
                {
                  cx: '0',
                  cy: String(Y_ZERO),
                  r: '9',
                  fill: 'var(--sk-card)',
                  stroke: 'var(--sk-blue-mid)',
                  'stroke-width': '3.5',
                },
                zg
              );
              createSvgEl(
                'circle',
                {
                  cx: '0',
                  cy: String(Y_ZERO),
                  r: '2.8',
                  fill: 'var(--sk-blue-mid)',
                },
                zg
              );
              if (copy === 1) zg.setAttribute('display', 'none');
              zeroItems.push({ slot: i, copy, g: zg });
            }
          }
        }
      }

      // Build scrolling x-axis sample ticks 1..N
      const xTicksGroup = svg.querySelector(`#${SLIDE_ID}-x-ticks`);
      const tickItems = [];
      if (xTicksGroup) {
        for (let i = 0; i < N; i++) {
          for (let copy = 0; copy < 2; copy++) {
            const tg = track(createSvgEl('g', {}, xTicksGroup));
            createSvgEl(
              'line',
              {
                x1: '0',
                y1: String(Y_ZERO),
                x2: '0',
                y2: String(Y_ZERO + 14),
                stroke: 'var(--sk-navy)',
                'stroke-width': '3.5',
                'stroke-linecap': 'round',
              },
              tg
            );
            const label = createSvgEl(
              'text',
              {
                x: '0',
                y: '662',
                'text-anchor': 'middle',
                'font-family': 'inherit',
                'font-size': '40',
                'font-weight': '650',
                fill: 'var(--sk-navy)',
              },
              tg
            );
            label.textContent = String(i + 1);
            if (copy === 1) tg.setAttribute('display', 'none');
            tickItems.push({ slot: i, copy, g: tg });
          }
        }
      }

      // Water layers 1..4 climbing the hero lighthouse
      const layersGroup = svg.querySelector(`#${SLIDE_ID}-layers`);
      const layerTicks = svg.querySelector(`#${SLIDE_ID}-layer-ticks`);
      const layers = [];
      for (let i = 1; i <= 4; i++) {
        let lg = svg.querySelector(`#${SLIDE_ID}-layer-${i}`);
        if (!lg && i === 4 && layersGroup) {
          lg = track(buildLayer4Fallback(layersGroup));
        }
        if (lg) {
          const rect = lg.querySelector('rect');
          const txt = lg.querySelector('text');
          const waves = lg.querySelectorAll('path');
          const origY = rect ? parseFloat(rect.getAttribute('y')) : yForMag(i * mavVal);
          const origH = rect ? parseFloat(rect.getAttribute('height')) : PX_PER_UNIT * mavVal;
          layers.push({
            g: lg,
            rect,
            txt,
            waves,
            origY,
            origH,
            bottomY: origY + origH,
          });
        }
      }

      // Detect any pre-existing fraction / result readouts by geometry
      const yAxis = svg.querySelector(`#${SLIDE_ID}-y-axis`);
      const xAxis = svg.querySelector(`#${SLIDE_ID}-x-axis`);
      const excluded = [yAxis, xAxis, peakLabel, mavLabel, layersGroup];
      const existing = findExistingReadouts(svg, excluded);

      const fxGroup = track(createSvgEl('g', { id: `${SLIDE_ID}-js-fx` }, svg));

      let fracPeakEl = existing.fracPeakEl;
      let fracPeakPos = existing.fracPeakPos;
      let fracMavEl = existing.fracMavEl;
      let fracMavPos = existing.fracMavPos;
      if (!fracPeakEl || !fracMavEl) {
        const fb = buildFractionFallback(fxGroup);
        if (!fracPeakEl) {
          fracPeakEl = fb.numEl;
          fracPeakPos = fb.numPos;
        }
        if (!fracMavEl) {
          fracMavEl = fb.denEl;
          fracMavPos = fb.denPos;
        }
      }

      let resultTextEl = existing.resultTextEl;
      let resultTextPos = existing.resultTextPos;
      if (!resultTextEl) {
        const rfb = buildResultFallback(fxGroup);
        resultTextEl = rfb.valEl;
        resultTextPos = rfb.valPos;
      }

      // Initialize dynamic text values cleanly to "–" until calculated
      fracPeakEl.textContent = '–';
      fracMavEl.textContent = '–';
      resultTextEl.textContent = '–';

      // Build travelling data chips (all text >= 40 px)
      const peakChipEl = buildChip(fxGroup, 'var(--sk-accent)', 'var(--sk-accent-soft)', fmt2(peakVal));
      const mavChipEl = buildChip(fxGroup, 'var(--sk-blue-mid)', 'var(--sk-pale-strong)', fmt2(mavVal));
      const retChipEl = buildChip(fxGroup, 'var(--sk-navy)', 'var(--sk-card)', fmt2(ratioVal));

      state = {
        svg,
        N,
        peakIdx,
        secondIdx,
        peakVal,
        mavVal,
        ratioVal,
        partialMav,
        peakStr: fmt2(peakVal),
        mavStr: fmt2(mavVal),
        ratioStr: fmt2(ratioVal),
        frameSpan: N * DX,
        cloud1,
        cloud2,
        cloud3,
        seaBackRect,
        seaBackRightPath,
        seaFrontRect,
        mavLineLeft,
        mavLine,
        mavLineRight,
        waveRipplesGroup,
        ripples,
        pathPeak,
        pathMav,
        pathReturn,
        peakGuideLine,
        peakLabel,
        towerPeak,
        towerSecond,
        shadowPeak,
        shadowSecond,
        beamMain,
        peakClone,
        secondClone,
        shadowPeakClone,
        shadowSecondClone,
        beamClone,
        zeroItems,
        tickItems,
        layers,
        layerTicks,
        fracPeakEl,
        fracPeakPos,
        fracMavEl,
        fracMavPos,
        resultTextEl,
        resultTextPos,
        peakChipEl,
        mavChipEl,
        retChipEl,
        createdNodes,
        currentStep: 1,
        stepStarted: 0,
        prevStep: 0,
        prevSnap: null,
        cache: Object.create(null),
      };
    },

    step(n, api) {
      if (!state) return;
      const nowT = api && Number.isFinite(api.stepStarted) ? api.stepStarted : state.stepStarted;
      if (state.currentStep !== n) {
        // Snapshot the current visual state so step changes blend smoothly without restart or jump
        const prevLocal = Math.max(0, nowT - state.stepStarted);
        state.prevSnap =
          state.currentStep === 2 ? evalStep2(prevLocal, state) : evalStep1(prevLocal, state);
        state.prevStep = state.currentStep;
        state.currentStep = n;
      }
      state.stepStarted = nowT;
    },

    draw(api, t, dt) {
      if (!state) return;
      const s = state;
      const c = s.cache;
      const startT = api && Number.isFinite(api.stepStarted) ? api.stepStarted : s.stepStarted;
      const tLocal = Math.max(0, t - startT);

      // Pure state evaluation from (t, step, stepStarted)
      let st = s.currentStep >= 2 ? evalStep2(tLocal, s) : evalStep1(tLocal, s);

      // Smooth cross-blend on step change so transitions never jump
      if (s.prevSnap && s.prevStep > 0 && tLocal < BLEND_DUR) {
        const b = easeInOutCubic(tLocal / BLEND_DUR);
        const p = s.prevSnap;
        const rawDiff = wrapMod(st.shift - p.shift + s.N / 2, s.N) - s.N / 2;
        st = Object.assign({}, st, {
          shift: p.shift + rawDiff * b,
          allowWrap: p.allowWrap || st.allowWrap,
          mavLevel: lerp(p.mavLevel, st.mavLevel, b),
          peakX1: lerp(p.peakX1, st.peakX1, b),
          peakX2: lerp(p.peakX2, st.peakX2, b),
          peakOp: lerp(p.peakOp, st.peakOp, b),
          peakLabelOp: lerp(p.peakLabelOp, st.peakLabelOp, b),
          layersFade: lerp(p.layersFade, st.layersFade, b),
          layersP: [
            lerp(p.layersP[0], st.layersP[0], b),
            lerp(p.layersP[1], st.layersP[1], b),
            lerp(p.layersP[2], st.layersP[2], b),
            lerp(p.layersP[3], st.layersP[3], b),
          ],
        });
      }

      // 1. Continuous ambient life: distant coastal clouds drifting on independent periods
      if (s.cloud1) {
        const cx = 382 + 16 * Math.sin((t * Math.PI * 2) / 14.0);
        const cy = 418 + 2.2 * Math.cos((t * Math.PI * 2) / 9.5);
        setAttrCached(c, 'cl1', s.cloud1, 'transform', `translate(${cx.toFixed(1)} ${cy.toFixed(1)})`);
      }
      if (s.cloud2) {
        const cx = 1038 + 20 * Math.sin((t * Math.PI * 2) / 19.0 + 1.4);
        const cy = 364 + 1.8 * Math.cos((t * Math.PI * 2) / 11.2 + 0.8);
        setAttrCached(c, 'cl2', s.cloud2, 'transform', `translate(${cx.toFixed(1)} ${cy.toFixed(1)})`);
      }
      if (s.cloud3) {
        const cx = 1826 + 12 * Math.sin((t * Math.PI * 2) / 12.0 + 2.8);
        const cy = 482 + 1.6 * Math.cos((t * Math.PI * 2) / 8.7 + 1.2);
        setAttrCached(c, 'cl3', s.cloud3, 'transform', `translate(${cx.toFixed(1)} ${cy.toFixed(1)})`);
      }

      // 2. Calm sea surface height (MAV level) & drifting ripples
      const seaY = yForMag(st.mavLevel);
      const seaH = Math.max(0, Y_ZERO - seaY);
      const seaYStr = seaY.toFixed(1);
      const seaHStr = seaH.toFixed(1);

      if (s.seaBackRect) {
        setAttrCached(c, 'sbr-y', s.seaBackRect, 'y', seaYStr);
        setAttrCached(c, 'sbr-h', s.seaBackRect, 'height', seaHStr);
      }
      if (s.seaBackRightPath) {
        setAttrCached(c, 'sbrp-d', s.seaBackRightPath, 'd', `M 1424 ${seaYStr} L 1920 ${seaYStr} L 1920 686 L 1424 686 Z`);
      }
      if (s.seaFrontRect) {
        setAttrCached(c, 'sfr-y', s.seaFrontRect, 'y', seaYStr);
        setAttrCached(c, 'sfr-h', s.seaFrontRect, 'height', seaHStr);
      }
      if (s.mavLineLeft) {
        setAttrCached(c, 'mll-y1', s.mavLineLeft, 'y1', seaYStr);
        setAttrCached(c, 'mll-y2', s.mavLineLeft, 'y2', seaYStr);
      }
      if (s.mavLine) {
        setAttrCached(c, 'ml-y1', s.mavLine, 'y1', seaYStr);
        setAttrCached(c, 'ml-y2', s.mavLine, 'y2', seaYStr);
        const sw = 4.5 + 1.8 * st.mavPulse;
        setAttrCached(c, 'ml-sw', s.mavLine, 'stroke-width', sw.toFixed(2));
      }
      if (s.mavLineRight) {
        setAttrCached(c, 'mlr-y1', s.mavLineRight, 'y1', seaYStr);
        setAttrCached(c, 'mlr-y2', s.mavLineRight, 'y2', seaYStr);
      }
      if (s.waveRipplesGroup) {
        const dy = seaY - 533;
        setAttrCached(c, 'wrg-tf', s.waveRipplesGroup, 'transform', `translate(0 ${dy.toFixed(1)})`);
      }
      if (s.ripples) {
        const rxA = -wrapMod(t * 22, s.ripples.tileW);
        const rxB = -wrapMod(t * 13 + 70, s.ripples.tileW);
        setAttrCached(c, 'ripA', s.ripples.layerA, 'transform', `translate(${rxA.toFixed(1)} 0)`);
        setAttrCached(c, 'ripB', s.ripples.layerB, 'transform', `translate(${rxB.toFixed(1)} 0)`);
      }

      // 3. Towers & seabed ground shadows moving seamlessly with exact sample spacing
      const shiftPx = st.shift * DX;
      if (s.towerPeak) {
        positionTowerPair(
          c,
          'tpk',
          s.towerPeak,
          s.peakClone,
          s.shadowPeak,
          s.shadowPeakClone,
          s.peakIdx,
          shiftPx,
          st.allowWrap,
          s.frameSpan
        );
      }
      if (s.towerSecond && s.secondIdx >= 0) {
        positionTowerPair(
          c,
          'tsc',
          s.towerSecond,
          s.secondClone,
          s.shadowSecond,
          s.shadowSecondClone,
          s.secondIdx,
          shiftPx,
          st.allowWrap,
          s.frameSpan
        );
      }

      // 4. Lighthouse Fresnel beam slow natural sweep (independent rhythm ~4.4 s)
      const bWave = 0.5 + 0.5 * Math.cos((t * Math.PI * 2) / 4.4);
      const beamSX = 0.28 + 0.72 * bWave;
      const beamOp = 0.28 + 0.56 * bWave;
      const beamTf = `translate(0 346) scale(${beamSX.toFixed(3)} 1) translate(0 -346)`;
      const beamOpStr = beamOp.toFixed(3);
      if (s.beamMain) {
        setAttrCached(c, 'bm-tf', s.beamMain, 'transform', beamTf);
        setAttrCached(c, 'bm-op', s.beamMain, 'opacity', beamOpStr);
      }
      if (s.beamClone) {
        setAttrCached(c, 'bc-tf', s.beamClone, 'transform', beamTf);
        setAttrCached(c, 'bc-op', s.beamClone, 'opacity', beamOpStr);
      }

      // 5. Zero-value seabed markers
      for (let i = 0; i < s.zeroItems.length; i++) {
        const item = s.zeroItems[i];
        const rawX = xForSlot(item.slot) + shiftPx;
        let x;
        let vis;
        if (st.allowWrap) {
          const base = wrapMod(rawX - 210, s.frameSpan) + 210;
          x = item.copy === 0 ? base : base + s.frameSpan;
          vis = x >= 210 && x <= 1450;
        } else {
          x = rawX;
          vis = item.copy === 0 && x >= 210 && x <= 1450;
        }
        const key = `zm-${i}`;
        if (vis) {
          setAttrCached(c, `${key}-d`, item.g, 'display', 'inline');
          setAttrCached(c, `${key}-tf`, item.g, 'transform', `translate(${x.toFixed(1)} 0)`);
        } else {
          setAttrCached(c, `${key}-d`, item.g, 'display', 'none');
        }
      }

      // 6. Scrolling x-axis sample ticks 1..N with soft edge fades away from y-axis 0 label
      for (let i = 0; i < s.tickItems.length; i++) {
        const item = s.tickItems[i];
        const rawX = xForSlot(item.slot) + shiftPx;
        let x;
        let vis;
        if (st.allowWrap) {
          const base = wrapMod(rawX - 210, s.frameSpan) + 210;
          x = item.copy === 0 ? base : base + s.frameSpan;
          vis = x >= 232 && x <= 1424;
        } else {
          x = rawX;
          vis = item.copy === 0 && x >= 232 && x <= 1424;
        }
        const key = `tk-${i}`;
        if (vis) {
          let op = 1;
          if (x < 272) op = clamp((x - 238) / 34, 0, 1);
          else if (x > 1384) op = clamp((1418 - x) / 34, 0, 1);
          setAttrCached(c, `${key}-d`, item.g, 'display', 'inline');
          setAttrCached(c, `${key}-tf`, item.g, 'transform', `translate(${x.toFixed(1)} 0)`);
          setAttrCached(c, `${key}-op`, item.g, 'opacity', op.toFixed(2));
        } else {
          setAttrCached(c, `${key}-d`, item.g, 'display', 'none');
        }
      }

      // 7. Peak guide line & Peak label
      if (s.peakGuideLine) {
        setAttrCached(c, 'pg-x1', s.peakGuideLine, 'x1', st.peakX1.toFixed(1));
        setAttrCached(c, 'pg-x2', s.peakGuideLine, 'x2', st.peakX2.toFixed(1));
        setAttrCached(c, 'pg-op', s.peakGuideLine, 'opacity', st.peakOp.toFixed(3));
        const pgOff = -wrapMod(t * 16, 24);
        setAttrCached(c, 'pg-do', s.peakGuideLine, 'stroke-dashoffset', pgOff.toFixed(1));
      }
      if (s.peakLabel) {
        setAttrCached(c, 'pl-op', s.peakLabel, 'opacity', st.peakLabelOp.toFixed(3));
      }

      // 8. Marching dashed flow paths toward fraction and back to B
      if (s.pathPeak) {
        const off = -wrapMod(t * st.dashSpeedPeak, 17);
        setAttrCached(c, 'pp-do', s.pathPeak, 'stroke-dashoffset', off.toFixed(1));
      }
      if (s.pathMav) {
        const off = -wrapMod(t * st.dashSpeedMav, 17);
        setAttrCached(c, 'pm-do', s.pathMav, 'stroke-dashoffset', off.toFixed(1));
      }
      if (s.pathReturn) {
        const off = -wrapMod(t * st.dashSpeedRet, 19);
        setAttrCached(c, 'pr-do', s.pathReturn, 'stroke-dashoffset', off.toFixed(1));
      }

      // 9. Travelling numeric chips
      applyChip(c, 'cpk', s.peakChipEl, st.peakChip);
      applyChip(c, 'cmv', s.mavChipEl, st.mavChip);
      applyChip(c, 'crt', s.retChipEl, st.retChip);

      // 10. Fraction numerator, denominator & result readout beside B
      applyPopText(
        c,
        'fpk',
        s.fracPeakEl,
        s.fracPeakPos,
        st.showPeakVal ? s.peakStr : '–',
        st.readoutFade,
        st.peakPop
      );
      applyPopText(
        c,
        'fmv',
        s.fracMavEl,
        s.fracMavPos,
        st.showMavVal ? s.mavStr : '–',
        st.readoutFade,
        st.mavPop
      );
      applyPopText(
        c,
        'res',
        s.resultTextEl,
        s.resultTextPos,
        st.showRatioVal ? s.ratioStr : '–',
        st.readoutFade,
        st.ratioPop
      );

      // 11. Four stacked layers of water height (MAV = 1.00 each) climbing the hero tower
      if (s.layerTicks) {
        const ltOp = st.layersFade * clamp(st.layersP[0] * 1.4, 0, 1);
        setAttrCached(c, 'ltk-op', s.layerTicks, 'opacity', ltOp.toFixed(3));
      }
      for (let i = 0; i < s.layers.length; i++) {
        const lay = s.layers[i];
        const p = st.layersP[i] || 0;
        const op = st.layersFade * clamp(p * 3.5, 0, 1);
        setAttrCached(c, `ly${i}-op`, lay.g, 'opacity', op.toFixed(3));
        if (lay.rect) {
          const h = Math.max(0.5, lay.origH * p);
          const y = lay.bottomY - h;
          setAttrCached(c, `ly${i}-ry`, lay.rect, 'y', y.toFixed(1));
          setAttrCached(c, `ly${i}-rh`, lay.rect, 'height', h.toFixed(1));
        }
        const waveOp = p >= 0.65 ? clamp((p - 0.65) / 0.35, 0, 1) : 0;
        for (let w = 0; w < lay.waves.length; w++) {
          setAttrCached(c, `ly${i}-w${w}`, lay.waves[w], 'opacity', waveOp.toFixed(2));
        }
        if (lay.txt) {
          const tOp = p >= 0.45 ? clamp((p - 0.45) / 0.4, 0, 1) : 0;
          setAttrCached(c, `ly${i}-top`, lay.txt, 'opacity', tOp.toFixed(2));
        }
      }
    },

    dispose() {
      if (!state) return;
      for (let i = 0; i < state.createdNodes.length; i++) {
        const node = state.createdNodes[i];
        if (node && node.parentNode) node.parentNode.removeChild(node);
      }
      state = null;
    },
  });
})();
