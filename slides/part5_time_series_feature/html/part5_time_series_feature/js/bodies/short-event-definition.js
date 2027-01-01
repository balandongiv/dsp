Scene.register('short-event-definition', {
  setup(api) {
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector(`#short-event-definition-${id}`);

    const DATA = [0, 0, 4, 0, 0, 0, 0, 0];
    const STREAM_PERIOD = 10;
    const LONG_START = 0;
    const LONG_COUNT = 8;
    const SHORT_START = 0;
    const SHORT_COUNT = 4;
    const PULSE_HOME = DATA.findIndex((v) => v > 0);
    const PULSE_VAL = DATA[PULSE_HOME];

    function sumRange(arr, start, count) {
      let s = 0;
      for (let i = start; i < start + count; i += 1) {
        s += arr[i];
      }
      return s;
    }

    const LONG_SUM = sumRange(DATA, LONG_START, LONG_COUNT);
    const SHORT_SUM = sumRange(DATA, SHORT_START, SHORT_COUNT);
    const LONG_AVG = LONG_SUM / LONG_COUNT;
    const SHORT_AVG = SHORT_SUM / SHORT_COUNT;

    const PLOT_LEFT = 248;
    const CELL_W = 85;
    const Y_ZERO = 706;
    const Y_UNIT = 83;
    const AREA_PX = CELL_W * PULSE_VAL * Y_UNIT;
    const LONG_LEFT = PLOT_LEFT + LONG_START * CELL_W;
    const LONG_RIGHT = PLOT_LEFT + (LONG_START + LONG_COUNT) * CELL_W;
    const SHORT_LEFT = PLOT_LEFT + SHORT_START * CELL_W;
    const SHORT_RIGHT = PLOT_LEFT + (SHORT_START + SHORT_COUNT) * CELL_W;
    const PULSE_LEFT_HOME = PLOT_LEFT + PULSE_HOME * CELL_W;
    const PULSE_RIGHT_HOME = PULSE_LEFT_HOME + CELL_W;

    const xCellLeft = (i) => PLOT_LEFT + i * CELL_W;
    const xOf = (i) => PLOT_LEFT + (i + 0.5) * CELL_W;
    const yOf = (v) => Y_ZERO - v * Y_UNIT;

    const el = {
      gridLines: q('grid-lines'),
      sliceLines: q('slice-lines'),
      yTicks: q('y-ticks'),
      xTicks: q('x-ticks'),
      stems: q('stems'),
      flyingPackets: q('flying-packets'),
      stripeLong: q('stripe-long'),
      pulseBlock: q('pulse-block'),
      pulseUnits: q('pulse-units'),
      pulseGhost: q('pulse-ghost'),
      spreadShort: q('spread-short'),
      spreadShortClip: q('spread-short-clip-rect'),
      spreadShortFill: q('spread-short-fill'),
      spreadShortCells: q('spread-short-cells'),
      spreadShortOutline: q('spread-short-outline'),
      spreadLong: q('spread-long'),
      spreadLongClip: q('spread-long-clip-rect'),
      spreadLongTail: q('spread-long-tail-fill'),
      spreadLongHatch: q('spread-long-hatch'),
      spreadLongCells: q('spread-long-cells'),
      spreadLongOutline: q('spread-long-outline'),
      bracketShort: q('bracket-short'),
      bracketLong: q('bracket-long'),
      guideShort: q('guide-short'),
      guideLong: q('guide-long'),
      eqShort: q('eq-short'),
      shortNum: q('short-num'),
      shortDen: q('short-den'),
      shortRes: q('short-res'),
      eqLong: q('eq-long'),
      longNum: q('long-num'),
      longDen: q('long-den'),
      longRes: q('long-res'),
      knife: q('knife'),
    };

    const pulseBody = el.pulseBlock.querySelector('rect');
    const spreadShortLines = Array.from(el.spreadShortCells.querySelectorAll('line'));
    const spreadLongLines = Array.from(el.spreadLongCells.querySelectorAll('line'));
    const bracketShortPoly = el.bracketShort.querySelector('polyline');
    const bracketShortDots = Array.from(el.bracketShort.querySelectorAll('circle'));
    const bracketLongDots = Array.from(el.bracketLong.querySelectorAll('circle'));
    const guideShortLines = Array.from(el.guideShort.querySelectorAll('line'));
    const guideShortDot = el.guideShort.querySelector('circle');
    const guideLongDot = el.guideLong.querySelector('circle');
    const guideLongBar = el.guideLong.querySelector('line');

    function svgEl(tag, attrs, parent) {
      const node = document.createElementNS(SVG_NS, tag);
      for (const [k, v] of Object.entries(attrs)) {
        node.setAttribute(k, String(v));
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    el.gridLines.textContent = '';
    el.sliceLines.textContent = '';
    el.yTicks.textContent = '';
    el.xTicks.textContent = '';
    el.stems.textContent = '';
    el.flyingPackets.textContent = '';

    for (let v = 1; v <= PULSE_VAL; v += 1) {
      const y = yOf(v);
      svgEl('line', {
        x1: 216,
        y1: y,
        x2: 934,
        y2: y,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 1.8,
        'stroke-dasharray': '6 8',
      }, el.gridLines);
    }

    for (let i = 1; i < LONG_COUNT; i += 1) {
      const x = xCellLeft(i);
      svgEl('line', {
        x1: x,
        y1: 706,
        x2: x,
        y2: 738,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
      }, el.sliceLines);
    }

    for (let v = 0; v <= PULSE_VAL; v += 1) {
      const y = yOf(v);
      svgEl('line', {
        x1: 204,
        y1: y,
        x2: 216,
        y2: y,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }, el.yTicks);
      const txt = svgEl('text', {
        x: 196,
        y: y + 14,
        'text-anchor': 'end',
        'font-family': 'inherit',
        'font-weight': 650,
        'font-size': 44,
        fill: 'var(--sk-navy)',
      }, el.yTicks);
      txt.textContent = String(v);
    }

    for (let i = 0; i < LONG_COUNT; i += 1) {
      const x = xOf(i);
      svgEl('line', {
        x1: x,
        y1: 706,
        x2: x,
        y2: 715,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }, el.xTicks);
      const txt = svgEl('text', {
        x,
        y: 826,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': 650,
        'font-size': 44,
        fill: 'var(--sk-navy)',
      }, el.xTicks);
      txt.textContent = String(i + 1);
    }

    const stemNodes = [];
    for (let k = 0; k < STREAM_PERIOD; k += 1) {
      const g = svgEl('g', {}, el.stems);
      if (k === 0) {
        svgEl('line', {
          x1: 0,
          y1: yOf(0),
          x2: 0,
          y2: yOf(PULSE_VAL),
          stroke: 'var(--sk-accent)',
          'stroke-width': 5,
          'stroke-linecap': 'round',
        }, g);
        svgEl('circle', {
          cx: 0,
          cy: yOf(PULSE_VAL),
          r: 6.5,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }, g);
      } else {
        svgEl('circle', {
          cx: 0,
          cy: yOf(0),
          r: 6,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 3.5,
        }, g);
      }
      stemNodes.push(g);
    }

    function makePacket(text, fill, stroke) {
      const g = svgEl('g', { opacity: 0 }, el.flyingPackets);
      svgEl('rect', {
        x: -28,
        y: -24,
        width: 56,
        height: 48,
        rx: 10,
        fill,
        stroke,
        'stroke-width': 3.5,
      }, g);
      const label = svgEl('text', {
        x: 0,
        y: 14,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': 650,
        'font-size': 44,
        fill: 'var(--sk-navy)',
      }, g);
      label.textContent = text;
      return g;
    }

    const packets = {
      longNum: makePacket(String(LONG_SUM), 'var(--sk-accent-soft)', 'var(--sk-accent)'),
      longDen: makePacket(String(LONG_COUNT), 'var(--sk-pale-strong)', 'var(--sk-blue-line)'),
      shortNum: makePacket(String(SHORT_SUM), 'var(--sk-accent-soft)', 'var(--sk-accent)'),
      shortDen: makePacket(String(SHORT_COUNT), 'var(--sk-card)', 'var(--sk-accent)'),
    };

    const cache = new WeakMap();
    function setAttr(node, name, val) {
      let map = cache.get(node);
      if (!map) {
        map = Object.create(null);
        cache.set(node, map);
      }
      if (map[name] !== val) {
        map[name] = val;
        node.setAttribute(name, val);
      }
    }

    function setText(node, str) {
      let map = cache.get(node);
      if (!map) {
        map = Object.create(null);
        cache.set(node, map);
      }
      if (map.__text !== str) {
        map.__text = str;
        node.textContent = str;
      }
    }

    const f = (n) => n.toFixed(1);
    const f2 = (n) => n.toFixed(2);
    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const lerp = (a, b, p) => a + (b - a) * p;
    const easeInOutCubic = (p) => {
      const c = clamp(p, 0, 1);
      return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
    };

    function beatShift(progress, steps) {
      if (progress <= 0) return 0;
      if (progress >= 1) return steps;
      const scaled = progress * steps;
      const idx = Math.floor(scaled);
      const frac = clamp((scaled - idx) / 0.72, 0, 1);
      return idx + easeInOutCubic(frac);
    }

    function wrapSlot(v) {
      let s = ((v % STREAM_PERIOD) + STREAM_PERIOD) % STREAM_PERIOD;
      if (s >= 8.5) s -= STREAM_PERIOD;
      return s;
    }

    function popTransform(cx, cy, age) {
      if (age < 0 || age > 0.32) return '';
      const s = 1 + 0.18 * Math.sin(clamp(age / 0.32, 0, 1) * Math.PI);
      return `translate(${cx} ${cy}) scale(${s.toFixed(3)}) translate(${-cx} ${-cy})`;
    }

    function windowSum(u, start, count) {
      const slot = Math.round(u);
      return slot >= start && slot < start + count ? PULSE_VAL : 0;
    }

    function applyPacket(node, localT, t0, t1, x0, y0, cx, cy, x1, y1) {
      if (localT < t0 || localT > t1) {
        setAttr(node, 'opacity', '0');
        return;
      }
      const p = clamp((localT - t0) / (t1 - t0), 0, 1);
      const ep = easeInOutCubic(p);
      const omt = 1 - ep;
      const x = omt * omt * x0 + 2 * omt * ep * cx + ep * ep * x1;
      const y = omt * omt * y0 + 2 * omt * ep * cy + ep * ep * y1;
      let op = 1;
      let sc = 1;
      if (p < 0.14) {
        const k = p / 0.14;
        op = k;
        sc = lerp(0.68, 1, k);
      } else if (p > 0.84) {
        const k = (p - 0.84) / 0.16;
        op = 1 - k;
        sc = lerp(1, 0.52, k);
      }
      setAttr(node, 'opacity', f2(op));
      setAttr(node, 'transform', `translate(${f(x)} ${f(y)}) scale(${sc.toFixed(3)})`);
    }

    function applySpreadShort(left, right, h, opacity) {
      const op = clamp(opacity, 0, 1);
      setAttr(el.spreadShort, 'opacity', f2(op));
      if (op <= 0.01 || h <= 0.4) {
        setAttr(el.spreadShortClip, 'height', '0');
        return;
      }
      const w = Math.max(0, right - left);
      const yTop = Y_ZERO - h;
      setAttr(el.spreadShortClip, 'x', f(left - 4));
      setAttr(el.spreadShortClip, 'y', f(yTop - 4));
      setAttr(el.spreadShortClip, 'width', f(w + 8));
      setAttr(el.spreadShortClip, 'height', f(h + 7));
      setAttr(el.spreadShortFill, 'x', f(left));
      setAttr(el.spreadShortFill, 'y', f(yTop));
      setAttr(el.spreadShortFill, 'width', f(w));
      setAttr(el.spreadShortFill, 'height', f(h));
      setAttr(
        el.spreadShortOutline,
        'points',
        `${f(left)},${Y_ZERO} ${f(left)},${f(yTop)} ${f(right)},${f(yTop)} ${f(right)},${Y_ZERO}`
      );
      const cellY1 = f(Math.min(704, yTop + 2));
      for (let i = 0; i < spreadShortLines.length; i += 1) {
        setAttr(spreadShortLines[i], 'y1', cellY1);
      }
    }

    function applySpreadLong(left, right, h, opacity) {
      const op = clamp(opacity, 0, 1);
      setAttr(el.spreadLong, 'opacity', f2(op));
      if (op <= 0.01 || h <= 0.4) {
        setAttr(el.spreadLongClip, 'height', '0');
        return;
      }
      const w = Math.max(0, right - left);
      const yTop = Y_ZERO - h;
      const tailLeft = Math.max(SHORT_RIGHT, left);
      const tailW = Math.max(0, right - tailLeft);
      setAttr(el.spreadLongClip, 'x', f(left - 4));
      setAttr(el.spreadLongClip, 'y', f(yTop - 4));
      setAttr(el.spreadLongClip, 'width', f(w + 8));
      setAttr(el.spreadLongClip, 'height', f(h + 7));
      setAttr(el.spreadLongTail, 'x', f(tailLeft));
      setAttr(el.spreadLongTail, 'y', f(yTop));
      setAttr(el.spreadLongTail, 'width', f(tailW));
      setAttr(el.spreadLongTail, 'height', f(h));
      setAttr(el.spreadLongHatch, 'x', f(left));
      setAttr(el.spreadLongHatch, 'y', f(yTop));
      setAttr(el.spreadLongHatch, 'width', f(w));
      setAttr(el.spreadLongHatch, 'height', f(h));
      setAttr(
        el.spreadLongOutline,
        'points',
        `${f(left)},${Y_ZERO} ${f(left)},${f(yTop)} ${f(right)},${f(yTop)} ${f(right)},${Y_ZERO}`
      );
      const cellY1 = f(Math.min(705, yTop + 1.5));
      for (let i = 0; i < spreadLongLines.length; i += 1) {
        setAttr(spreadLongLines[i], 'y1', cellY1);
      }
    }

    function applyBracketShort(leftX, rightX, opacity) {
      setAttr(el.bracketShort, 'opacity', f2(clamp(opacity, 0, 1)));
      setAttr(
        bracketShortPoly,
        'points',
        `${f(leftX)},708 ${f(leftX)},758 ${f(rightX)},758 ${f(rightX)},708`
      );
      setAttr(bracketShortDots[0], 'cx', f(leftX));
      setAttr(bracketShortDots[1], 'cx', f(rightX));
    }

    function applyEqText(node, text, cx, cy, age) {
      setText(node, text);
      setAttr(node, 'transform', popTransform(cx, cy, age));
    }

    function render(stepNum, t, stepAge) {
      const hatchShift = ((t * 11) % 16).toFixed(2);
      setAttr(el.stripeLong, 'patternTransform', `rotate(45) translate(${hatchShift} 0)`);

      const shortDotR = (4 + 0.65 * Math.sin(t * 2.1 + 0.4)).toFixed(2);
      const longDotR = (4 + 0.65 * Math.sin(t * 1.5 + 2.0)).toFixed(2);
      setAttr(bracketShortDots[0], 'r', shortDotR);
      setAttr(bracketShortDots[1], 'r', shortDotR);
      setAttr(bracketLongDots[0], 'r', longDotR);
      setAttr(bracketLongDots[1], 'r', longDotR);
      setAttr(guideShortDot, 'r', (6 + 0.9 * Math.sin(t * 2.6)).toFixed(2));
      setAttr(guideLongDot, 'r', (6 + 0.9 * Math.sin(t * 1.7 + 1.1)).toFixed(2));

      let u = PULSE_HOME;
      let ghostOp = 0;
      let pulseBodyFill = 0.78;
      let pulseBodyStroke = 1;
      let pulseUnitsOp = 1;
      let knifeLift = 0;

      let spreadLongArgs = [LONG_LEFT, LONG_RIGHT, 0, 0];
      let spreadShortArgs = [SHORT_LEFT, SHORT_RIGHT, 0, 0];
      let bracketShortArgs = [SHORT_LEFT, SHORT_RIGHT, 0];
      let guideLongOp = 0;
      let guideShortOp = 0;
      let guideShortX2 = 964;
      let guideShortBarOp = 1;
      let eqLongOp = 1;
      let eqShortOp = 0;

      let longNumTxt = '–';
      let longDenTxt = '–';
      let longResTxt = '–';
      let longNumAge = -1;
      let longDenAge = -1;
      let longResAge = -1;

      let shortNumTxt = '–';
      let shortDenTxt = '–';
      let shortResTxt = '–';
      let shortNumAge = -1;
      let shortDenAge = -1;
      let shortResAge = -1;

      setAttr(packets.longNum, 'opacity', '0');
      setAttr(packets.longDen, 'opacity', '0');
      setAttr(packets.shortNum, 'opacity', '0');
      setAttr(packets.shortDen, 'opacity', '0');

      if (stepNum <= 1) {
        const CYCLE = 9.0;
        const localT = stepAge % CYCLE;
        let shift = 5;
        if (localT < 1.8) {
          shift = beatShift(localT / 1.8, 5);
        } else if (localT >= 8.1) {
          shift = 5 + beatShift((localT - 8.1) / 0.9, 5);
        }
        u = wrapSlot(7 - shift);

        if (localT >= 1.8 && localT < 7.8) {
          ghostOp = 0.65 * clamp((localT - 1.8) / 0.3, 0, 1);
        } else if (localT >= 7.8 && localT < 8.15) {
          ghostOp = 0.65 * (1 - clamp((localT - 7.8) / 0.35, 0, 1));
        }

        applyPacket(packets.longNum, localT, 2.15, 3.05, xOf(PULSE_HOME), 510, 680, 680, 1003, 697);
        applyPacket(packets.longDen, localT, 2.4, 3.2, 588, 772, 860, 695, 1095, 697);

        if (stepAge >= 2.96) {
          longNumTxt = String(LONG_SUM);
          longNumAge = localT - 2.96;
        }
        if (stepAge >= 3.12) {
          longDenTxt = String(LONG_COUNT);
          longDenAge = localT - 3.12;
        }
        if (stepAge >= 4.08) {
          longResTxt = LONG_AVG.toFixed(1);
          longResAge = localT - 4.08;
        }

        if (localT >= 2.5 && localT < 7.8) {
          const m = easeInOutCubic((localT - 2.5) / 1.6);
          const left = lerp(PULSE_LEFT_HOME, LONG_LEFT, m);
          const right = lerp(PULSE_RIGHT_HOME, LONG_RIGHT, m);
          const h = AREA_PX / (right - left);
          const op = clamp((localT - 2.5) / 0.16, 0, 1);
          spreadLongArgs = [left, right, h, op];
          const dim = clamp(m / 0.45, 0, 1);
          pulseBodyFill = lerp(0.78, 0.16, dim);
          pulseBodyStroke = lerp(1, 0.2, dim);
          pulseUnitsOp = lerp(1, 0.2, dim);
          knifeLift = Math.sin(m * Math.PI);
        } else if (localT >= 7.8 && localT < 8.15) {
          const fade = 1 - clamp((localT - 7.8) / 0.35, 0, 1);
          spreadLongArgs = [LONG_LEFT, LONG_RIGHT, AREA_PX / (LONG_RIGHT - LONG_LEFT), fade];
          pulseBodyFill = lerp(0.78, 0.16, fade);
          pulseBodyStroke = lerp(1, 0.2, fade);
          pulseUnitsOp = lerp(1, 0.2, fade);
        }

        if (localT >= 4.0 && localT < 7.8) {
          guideLongOp = clamp((localT - 4.0) / 0.35, 0, 1);
        } else if (localT >= 7.8 && localT < 8.15) {
          guideLongOp = 1 - clamp((localT - 7.8) / 0.35, 0, 1);
        }
      } else if (stepNum === 2) {
        const CYCLE = 9.0;
        const cycleIdx = Math.floor(stepAge / CYCLE);
        const localT = stepAge % CYCLE;
        u = PULSE_HOME;
        ghostOp = 0.65;
        eqShortOp = 1;

        spreadLongArgs = [LONG_LEFT, LONG_RIGHT, AREA_PX / (LONG_RIGHT - LONG_LEFT), 1];
        guideLongOp = 1;
        longNumTxt = String(LONG_SUM);
        longDenTxt = String(LONG_COUNT);
        longResTxt = LONG_AVG.toFixed(1);

        if (localT < 0.7) {
          const p = easeInOutCubic(localT / 0.7);
          const lx = lerp(242, SHORT_LEFT, p);
          const rx = lerp(626, SHORT_RIGHT, p);
          const baseOp = cycleIdx === 0 ? 0 : 0.35;
          bracketShortArgs = [lx, rx, lerp(baseOp, 1, p)];
        } else if (localT >= 8.3) {
          const p = easeInOutCubic((localT - 8.3) / 0.7);
          const lx = lerp(SHORT_LEFT, 242, p);
          const rx = lerp(SHORT_RIGHT, 626, p);
          bracketShortArgs = [lx, rx, lerp(1, 0.35, p)];
        } else {
          bracketShortArgs = [SHORT_LEFT, SHORT_RIGHT, 1];
        }

        applyPacket(packets.shortNum, localT, 0.7, 1.55, xOf(PULSE_HOME), 510, 710, 620, 1003, 625);
        applyPacket(packets.shortDen, localT, 0.95, 1.75, 418, 758, 680, 590, 1095, 625);

        if (stepAge >= 1.48) {
          shortNumTxt = String(SHORT_SUM);
          shortNumAge = localT - 1.48;
        }
        if (stepAge >= 1.68) {
          shortDenTxt = String(SHORT_COUNT);
          shortDenAge = localT - 1.68;
        }
        if (stepAge >= 2.86) {
          shortResTxt = SHORT_AVG.toFixed(2);
          shortResAge = localT - 2.86;
        }

        if (localT < 1.1) {
          const warm = cycleIdx === 0 ? easeInOutCubic(clamp(localT / 0.55, 0, 1)) : 1;
          pulseBodyFill = lerp(0.16, 0.78, warm);
          pulseBodyStroke = lerp(0.2, 1, warm);
          pulseUnitsOp = lerp(0.2, 1, warm);
        } else if (localT < 7.4) {
          const m = easeInOutCubic((localT - 1.1) / 1.75);
          const left = lerp(PULSE_LEFT_HOME, SHORT_LEFT, m);
          const right = lerp(PULSE_RIGHT_HOME, SHORT_RIGHT, m);
          const h = AREA_PX / (right - left);
          const op = clamp((localT - 1.1) / 0.16, 0, 1);
          spreadShortArgs = [left, right, h, op];
          const dim = clamp(m / 0.45, 0, 1);
          pulseBodyFill = lerp(0.78, 0.16, dim);
          pulseBodyStroke = lerp(1, 0.2, dim);
          pulseUnitsOp = lerp(1, 0.2, dim);
          knifeLift = Math.sin(m * Math.PI);
        } else if (localT < 8.2) {
          const fade = 1 - clamp((localT - 7.4) / 0.8, 0, 1);
          spreadShortArgs = [SHORT_LEFT, SHORT_RIGHT, AREA_PX / (SHORT_RIGHT - SHORT_LEFT), fade];
          pulseBodyFill = lerp(0.78, 0.16, fade);
          pulseBodyStroke = lerp(1, 0.2, fade);
          pulseUnitsOp = lerp(1, 0.2, fade);
        }

        if (localT >= 2.75 && localT < 7.4) {
          const p = easeInOutCubic((localT - 2.75) / 0.45);
          guideShortOp = clamp((localT - 2.75) / 0.18, 0, 1);
          guideShortX2 = lerp(588, 964, p);
          guideShortBarOp = p > 0.78 ? clamp((p - 0.78) / 0.22, 0, 1) : 0;
        } else if (localT >= 7.4 && localT < 8.2) {
          guideShortOp = 1 - clamp((localT - 7.4) / 0.8, 0, 1);
          guideShortX2 = 964;
          guideShortBarOp = 1;
        }
      } else {
        const CYCLE = 9.6;
        const phaseT = (stepAge + 7.8) % CYCLE;
        eqShortOp = 1;

        let shift = 5;
        if (phaseT < 2.0) {
          shift = beatShift(phaseT / 2.0, 5);
        } else if (phaseT >= 7.8) {
          shift = 5 + beatShift((phaseT - 7.8) / 1.8, 5);
        }
        u = wrapSlot(7 - shift);

        const inLong = windowSum(u, LONG_START, LONG_COUNT) > 0;
        const inShort = windowSum(u, SHORT_START, SHORT_COUNT) > 0;

        if (phaseT >= 1.85 && phaseT < 7.8) {
          ghostOp = 0.65 * clamp((phaseT - 1.85) / 0.2, 0, 1);
        } else if (phaseT >= 7.8 && phaseT < 8.1) {
          ghostOp = 0.65 * (1 - clamp((phaseT - 7.8) / 0.3, 0, 1));
        }

        const longStartX = xOf(7);
        applyPacket(packets.longNum, phaseT, 0.0, 0.74, longStartX, 510, 915, 650, 1003, 697);
        applyPacket(packets.longDen, phaseT, 0.14, 0.84, 588, 772, 860, 745, 1095, 697);

        if (inLong) {
          if (phaseT >= 0.68 || phaseT >= 7.8) {
            longNumTxt = String(LONG_SUM);
            longNumAge = phaseT < 7.8 ? phaseT - 0.68 : -1;
          }
          if (phaseT >= 0.78 || phaseT >= 7.8) {
            longDenTxt = String(LONG_COUNT);
            longDenAge = phaseT < 7.8 ? phaseT - 0.78 : -1;
          }
          if (phaseT >= 0.85 || phaseT >= 7.8) {
            longResTxt = LONG_AVG.toFixed(1);
            longResAge = phaseT < 7.8 ? phaseT - 0.85 : -1;
          }
        }

        const longHFull = AREA_PX / (LONG_RIGHT - LONG_LEFT);
        if (phaseT < 0.8) {
          const p = easeInOutCubic(phaseT / 0.8);
          spreadLongArgs = [LONG_LEFT, LONG_RIGHT, longHFull * p, clamp(phaseT / 0.12, 0, 1)];
          guideLongOp = phaseT >= 0.6 ? clamp((phaseT - 0.6) / 0.25, 0, 1) : 0;
        } else if (phaseT < 8.55) {
          spreadLongArgs = [LONG_LEFT, LONG_RIGHT, longHFull, 1];
          guideLongOp = 1;
        } else if (phaseT < 8.95) {
          const fade = 1 - clamp((phaseT - 8.55) / 0.4, 0, 1);
          spreadLongArgs = [LONG_LEFT, LONG_RIGHT, longHFull, fade];
          guideLongOp = fade;
        }

        let bShortOp = 0.48;
        if (phaseT >= 1.35 && phaseT < 8.55) {
          bShortOp = phaseT < 1.65 ? lerp(0.48, 1, (phaseT - 1.35) / 0.3) : 1;
        } else if (phaseT >= 8.55 && phaseT < 8.95) {
          bShortOp = lerp(1, 0.48, (phaseT - 8.55) / 0.4);
        }
        bracketShortArgs = [SHORT_LEFT, SHORT_RIGHT, bShortOp];

        const shortLaunchX = xOf(wrapSlot(7 - beatShift(1.45 / 2.0, 5)));
        applyPacket(packets.shortNum, phaseT, 1.45, 2.25, shortLaunchX, 510, 750, 620, 1003, 625);
        applyPacket(packets.shortDen, phaseT, 1.6, 2.4, 418, 758, 680, 622, 1095, 625);

        if (inShort) {
          if (phaseT >= 2.18) {
            shortNumTxt = String(SHORT_SUM);
            shortNumAge = phaseT < 7.8 ? phaseT - 2.18 : -1;
          }
          if (phaseT >= 2.34) {
            shortDenTxt = String(SHORT_COUNT);
            shortDenAge = phaseT < 7.8 ? phaseT - 2.34 : -1;
          }
          if (phaseT >= 3.22) {
            shortResTxt = SHORT_AVG.toFixed(2);
            shortResAge = phaseT < 7.8 ? phaseT - 3.22 : -1;
          }
        }

        const shortHFull = AREA_PX / (SHORT_RIGHT - SHORT_LEFT);
        if (phaseT >= 2.0 && phaseT < 7.8) {
          const m = easeInOutCubic((phaseT - 2.0) / 1.25);
          const left = lerp(PULSE_LEFT_HOME, SHORT_LEFT, m);
          const right = lerp(PULSE_RIGHT_HOME, SHORT_RIGHT, m);
          const h = AREA_PX / (right - left);
          spreadShortArgs = [left, right, h, clamp((phaseT - 2.0) / 0.14, 0, 1)];
          const dim = clamp(m / 0.45, 0, 1);
          pulseBodyFill = lerp(0.78, 0.16, dim);
          pulseBodyStroke = lerp(1, 0.2, dim);
          pulseUnitsOp = lerp(1, 0.2, dim);
          knifeLift = Math.sin(m * Math.PI);
        } else if (phaseT >= 7.8 && phaseT < 8.55) {
          spreadShortArgs = [SHORT_LEFT, SHORT_RIGHT, shortHFull, 1];
          const warm = clamp((phaseT - 7.8) / 0.32, 0, 1);
          pulseBodyFill = lerp(0.16, 0.78, warm);
          pulseBodyStroke = lerp(0.2, 1, warm);
          pulseUnitsOp = lerp(0.2, 1, warm);
        } else if (phaseT >= 8.55 && phaseT < 8.95) {
          const fade = 1 - clamp((phaseT - 8.55) / 0.4, 0, 1);
          spreadShortArgs = [SHORT_LEFT, SHORT_RIGHT, shortHFull, fade];
        }

        if (phaseT >= 3.1 && phaseT < 8.55) {
          const p = easeInOutCubic((phaseT - 3.1) / 0.36);
          guideShortOp = clamp((phaseT - 3.1) / 0.16, 0, 1);
          guideShortX2 = lerp(588, 964, p);
          guideShortBarOp = p > 0.78 ? clamp((p - 0.78) / 0.22, 0, 1) : 0;
        } else if (phaseT >= 8.55 && phaseT < 8.95) {
          guideShortOp = 1 - clamp((phaseT - 8.55) / 0.4, 0, 1);
          guideShortX2 = 964;
          guideShortBarOp = 1;
        }
      }

      if (stepNum >= 3) {
        longNumTxt = String(LONG_SUM);
        longDenTxt = String(LONG_COUNT);
        longResTxt = LONG_AVG.toFixed(1);
        shortNumTxt = String(SHORT_SUM);
        shortDenTxt = String(SHORT_COUNT);
        shortResTxt = SHORT_AVG.toFixed(2);
      }

      for (let k = 0; k < STREAM_PERIOD; k += 1) {
        const slot = wrapSlot(u + k);
        setAttr(stemNodes[k], 'transform', `translate(${f(xOf(slot))} 0)`);
      }
      const pulseShiftX = (u - PULSE_HOME) * CELL_W;
      setAttr(el.pulseBlock, 'transform', `translate(${f(pulseShiftX)} 0)`);
      setAttr(el.pulseGhost, 'opacity', f2(ghostOp));
      setAttr(pulseBody, 'fill-opacity', f2(pulseBodyFill));
      setAttr(pulseBody, 'stroke-opacity', f2(pulseBodyStroke));
      setAttr(el.pulseUnits, 'opacity', f2(pulseUnitsOp));

      applySpreadShort(spreadShortArgs[0], spreadShortArgs[1], spreadShortArgs[2], spreadShortArgs[3]);
      applySpreadLong(spreadLongArgs[0], spreadLongArgs[1], spreadLongArgs[2], spreadLongArgs[3]);
      applyBracketShort(bracketShortArgs[0], bracketShortArgs[1], bracketShortArgs[2]);

      setAttr(el.guideLong, 'opacity', f2(guideLongOp));
      setAttr(guideLongBar, 'opacity', guideLongOp > 0.05 ? '1' : '0');
      setAttr(el.guideShort, 'opacity', f2(guideShortOp));
      setAttr(guideShortLines[0], 'x2', f(guideShortX2));
      setAttr(guideShortLines[1], 'opacity', f2(guideShortBarOp));

      setAttr(el.eqLong, 'opacity', f2(eqLongOp));
      setAttr(el.eqShort, 'opacity', f2(eqShortOp));

      applyEqText(el.longNum, longNumTxt, 1003, 696, longNumAge);
      applyEqText(el.longDen, longDenTxt, 1095, 696, longDenAge);
      applyEqText(el.longRes, longResTxt, 1240, 694, longResAge);

      applyEqText(el.shortNum, shortNumTxt, 1003, 624, shortNumAge);
      applyEqText(el.shortDen, shortDenTxt, 1095, 624, shortDenAge);
      applyEqText(el.shortRes, shortResTxt, 1240, 622, shortResAge);

      const idleRot = Math.sin(t * 1.45) * 1.6;
      const kTx = -30 * knifeLift;
      const kTy = -16 * knifeLift;
      const kRot = idleRot - 3.2 * knifeLift;
      setAttr(
        el.knife,
        'transform',
        `translate(${f(kTx)} ${f(kTy)}) rotate(${kRot.toFixed(2)} 1662 722)`
      );
    }

    this._state = {
      step: 1,
      render,
      cache,
      el,
    };

    render(1, 0, 0);
  },

  step(n) {
    if (!this._state) return;
    const clamped = Math.max(1, Math.min(3, Math.floor(Number(n) || 1)));
    this._state.step = clamped;
  },

  draw(api, t) {
    if (!this._state) return;
    const started = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const stepAge = Math.max(0, t - started);
    this._state.render(this._state.step, t, stepAge);
  },

  dispose() {
    this._state = null;
  },
});
