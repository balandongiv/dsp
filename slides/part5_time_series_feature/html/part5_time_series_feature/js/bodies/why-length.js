Scene.register('why-length', (() => {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const BEAT_PERIOD = 1.15;
  const SWEEP_CYCLE = 14.0;
  const X_START = 462;
  const X_END = 1784;
  const BEATS = [512, 618, 730, 842, 940, 1054, 1156, 1274, 1374, 1486, 1586, 1696];

  const ROWS = [
    { id: 'r1', baseY: 442, endX: 798, count: 3, plateId: 'why-length-r1-plate', centerY: 426 },
    { id: 'r2', baseY: 566, endX: 1228, count: 7, plateId: 'why-length-r2-plate', centerY: 550 },
    { id: 'r3', baseY: 690, endX: 1784, count: 12, plateId: null, centerY: 674 },
  ];

  let els = null;
  let currentStep = 1;
  let cache = {};

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function lerp(a, b, s) {
    return (a + (b - a) * s).toFixed(1);
  }

  function setAttr(el, name, val, key) {
    if (!el) return;
    if (cache[key] === val) return;
    cache[key] = val;
    el.setAttribute(name, val);
  }

  function ecgOffset(x) {
    for (let i = 0; i < BEATS.length; i++) {
      const dx = x - BEATS[i];
      if (dx >= -38 && dx <= -20) {
        return -6 * Math.sin(((dx + 38) / 18) * Math.PI);
      }
      if (dx >= -11 && dx < -5) {
        return 4 * ((dx + 11) / 6);
      }
      if (dx >= -5 && dx < 0) {
        return 4 + (-35) * ((dx + 5) / 5);
      }
      if (dx >= 0 && dx < 6) {
        return -31 + 37 * (dx / 6);
      }
      if (dx >= 6 && dx <= 12) {
        return 6 * (1 - (dx - 6) / 6);
      }
      if (dx >= 18 && dx <= 42) {
        return -9 * Math.sin(((dx - 18) / 24) * Math.PI);
      }
      if (dx < -38) break;
    }
    return 0;
  }

  function heartCycle(phi) {
    let atrium = 0;
    if (phi >= 0.08 && phi <= 0.28) {
      atrium = Math.sin(((phi - 0.08) / 0.20) * Math.PI);
      atrium = atrium * atrium;
    }

    let vent = 0;
    if (phi >= 0.34 && phi < 0.43) {
      const u = (phi - 0.34) / 0.09;
      vent = Math.sin(u * Math.PI * 0.5);
    } else if (phi >= 0.43 && phi < 0.62) {
      const u = (phi - 0.43) / 0.19;
      vent = Math.cos(u * Math.PI * 0.5);
    } else if (phi >= 0.62 && phi < 0.80) {
      const u = (phi - 0.62) / 0.18;
      vent = -0.065 * Math.sin(u * Math.PI);
    } else if (phi >= 0.08 && phi <= 0.28) {
      vent = -0.04 * atrium;
    }

    let aorta = 0;
    if (phi >= 0.39 && phi <= 0.66) {
      const u = (phi - 0.39) / 0.27;
      aorta = Math.pow(Math.sin(u * Math.PI), 1.4);
    }

    let pulseFlash = 0;
    if (phi >= 0.34 && phi <= 0.50) {
      pulseFlash = Math.sin(((phi - 0.34) / 0.16) * Math.PI);
    }

    let ringT = -1;
    if (phi >= 0.35 && phi <= 0.60) {
      ringT = (phi - 0.35) / 0.25;
    }

    let wireT = -1;
    if (phi >= 0.36 && phi <= 0.56) {
      wireT = (phi - 0.36) / 0.20;
    }

    return { atrium, vent, aorta, pulseFlash, ringT, wireT };
  }

  function makeSvg(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) {
      node.setAttribute(k, attrs[k]);
    }
    return node;
  }

  function clearChildren(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function buildRowMarkers(slide) {
    return ROWS.map((row) => {
      const beatGroup = slide.querySelector(`#why-length-beats-${row.id}`);
      const dotGroup = slide.querySelector(`#why-length-dots-${row.id}`);
      clearChildren(beatGroup);
      clearChildren(dotGroup);

      const ticks = [];
      const dots = [];
      const brackets = [];

      const peakY = row.baseY - 31;
      const bracketY = row.baseY + 11;

      for (let i = 0; i < row.count; i++) {
        const bx = BEATS[i];
        const tick = makeSvg('line', {
          x1: bx,
          y1: peakY + 4,
          x2: bx,
          y2: bracketY,
          stroke: 'var(--sk-blue-mid)',
          'stroke-width': '1.6',
          'stroke-dasharray': '3 3',
          opacity: '0',
        });
        beatGroup.appendChild(tick);
        ticks.push(tick);

        const dot = makeSvg('circle', {
          cx: bx,
          cy: peakY,
          r: '4',
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-card)',
          'stroke-width': '1.5',
          opacity: '0',
        });
        dotGroup.appendChild(dot);
        dots.push(dot);

        if (i < row.count - 1) {
          const x1 = bx + 2;
          const x2 = BEATS[i + 1] - 2;
          const d = `M ${x1} ${bracketY - 3} V ${bracketY} H ${x2} V ${bracketY - 3}`;
          const br = makeSvg('path', {
            d,
            fill: 'none',
            stroke: 'var(--sk-blue-mid)',
            'stroke-width': '2.4',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
            opacity: '0',
          });
          beatGroup.appendChild(br);
          brackets.push(br);
        }
      }

      return {
        ...row,
        sweepRect: slide.querySelector(`#why-length-sweep-rect-${row.id}`),
        sweepBg: slide.querySelector(`#why-length-sweep-bg-${row.id}`),
        cursor: slide.querySelector(`#why-length-cursor-${row.id}`),
        cursorDot: slide.querySelector(`#why-length-cursor-dot-${row.id}`),
        plate: row.plateId ? slide.querySelector(`#${row.plateId}`) : null,
        ticks,
        dots,
        brackets,
      };
    });
  }

  return {
    setup(api) {
      const s = api.slide;
      cache = {};
      currentStep = 1;
      els = {
        shadow: s.querySelector('#why-length-shadow'),
        aorta: s.querySelector('#why-length-aorta-group'),
        atriumL: s.querySelector('#why-length-atrium-l'),
        atriumR: s.querySelector('#why-length-atrium-r'),
        heartCore: s.querySelector('#why-length-heart-core'),
        rvPath: s.querySelector('#why-length-rv-path'),
        lvPath: s.querySelector('#why-length-lv-path'),
        lvWallHint: s.querySelector('#why-length-lv-wall-hint'),
        lad: s.querySelector('#why-length-coronary-lad'),
        diag: s.querySelector('#why-length-coronary-diag'),
        marg: s.querySelector('#why-length-coronary-marg'),
        avGroove: s.querySelector('#why-length-av-valve-groove'),
        electrode: s.querySelector('#why-length-electrode'),
        electrodeRing: s.querySelector('#why-length-electrode-ring'),
        electrodeCore: s.querySelector('#why-length-electrode-core'),
        cableFlex: s.querySelector('#why-length-cable-flex'),
        cableFlexIn: s.querySelector('#why-length-cable-flex-in'),
        pulseMain: s.querySelector('#why-length-pulse-main'),
        pulseBranches: [
          s.querySelector('#why-length-pulse-r1'),
          s.querySelector('#why-length-pulse-r2'),
          s.querySelector('#why-length-pulse-r3'),
        ],
        rows: buildRowMarkers(s),
      };
    },

    step(n) {
      currentStep = n >= 2 ? 2 : 1;
    },

    draw(api, t) {
      if (!els) return;
      const safeT = Number.isFinite(t) ? t : 0;
      const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      const s2 = currentStep >= 2 ? smoothstep(0, 0.75, Math.max(0, safeT - stepStarted)) : 0;

      const phi = (((safeT % BEAT_PERIOD) + BEAT_PERIOD) % BEAT_PERIOD) / BEAT_PERIOD;
      const hc = heartCycle(phi);
      const vs = hc.vent;
      const as = hc.atrium;
      const ao = hc.aorta;

      // Heart chambers morphing (differential diastole <-> systole)
      const rvD =
        `M -58 ${lerp(520, 526, vs)} ` +
        `C ${lerp(14, 12, vs)} ${lerp(500, 508, vs)} ${lerp(98, 96, vs)} ${lerp(486, 494, vs)} ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} ` +
        `C ${lerp(142, 136, vs)} ${lerp(546, 536, vs)} ${lerp(148, 140, vs)} ${lerp(576, 566, vs)} ${lerp(156, 144, vs)} ${lerp(610, 594, vs)} ` +
        `C ${lerp(174, 162, vs)} ${lerp(678, 658, vs)} ${lerp(184, 174, vs)} ${lerp(720, 698, vs)} ${lerp(198, 186, vs)} ${lerp(756, 734, vs)} ` +
        `C ${lerp(126, 120, vs)} ${lerp(738, 720, vs)} ${lerp(12, 18, vs)} ${lerp(718, 704, vs)} -58 ${lerp(704, 692, vs)} Z`;

      const lvD =
        `M ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} ` +
        `C ${lerp(184, 180, vs)} ${lerp(476, 484, vs)} ${lerp(236, 230, vs)} ${lerp(482, 490, vs)} ${lerp(274, 264, vs)} ${lerp(504, 512, vs)} ` +
        `C ${lerp(312, 294, vs)} ${lerp(522, 528, vs)} ${lerp(322, 302, vs)} ${lerp(552, 554, vs)} ${lerp(316, 296, vs)} ${lerp(588, 586, vs)} ` +
        `C ${lerp(322, 296, vs)} ${lerp(652, 646, vs)} ${lerp(296, 274, vs)} ${lerp(738, 718, vs)} ${lerp(252, 238, vs)} ${lerp(782, 756, vs)} ` +
        `C ${lerp(226, 212, vs)} ${lerp(772, 750, vs)} ${lerp(212, 198, vs)} ${lerp(764, 742, vs)} ${lerp(198, 186, vs)} ${lerp(756, 734, vs)} ` +
        `C ${lerp(184, 174, vs)} ${lerp(720, 698, vs)} ${lerp(174, 162, vs)} ${lerp(678, 658, vs)} ${lerp(156, 144, vs)} ${lerp(610, 594, vs)} ` +
        `C ${lerp(148, 140, vs)} ${lerp(576, 566, vs)} ${lerp(142, 136, vs)} ${lerp(546, 536, vs)} ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} Z`;

      const coreD =
        `M -58 ${lerp(520, 526, vs)} ` +
        `C ${lerp(14, 12, vs)} ${lerp(500, 508, vs)} ${lerp(98, 96, vs)} ${lerp(486, 494, vs)} ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} ` +
        `C ${lerp(184, 180, vs)} ${lerp(476, 484, vs)} ${lerp(236, 230, vs)} ${lerp(482, 490, vs)} ${lerp(274, 264, vs)} ${lerp(504, 512, vs)} ` +
        `C ${lerp(312, 294, vs)} ${lerp(522, 528, vs)} ${lerp(322, 302, vs)} ${lerp(552, 554, vs)} ${lerp(316, 296, vs)} ${lerp(588, 586, vs)} ` +
        `C ${lerp(322, 296, vs)} ${lerp(652, 646, vs)} ${lerp(296, 274, vs)} ${lerp(738, 718, vs)} ${lerp(252, 238, vs)} ${lerp(782, 756, vs)} ` +
        `C ${lerp(226, 212, vs)} ${lerp(772, 750, vs)} ${lerp(212, 198, vs)} ${lerp(764, 742, vs)} ${lerp(198, 186, vs)} ${lerp(756, 734, vs)} ` +
        `C ${lerp(126, 120, vs)} ${lerp(738, 720, vs)} ${lerp(12, 18, vs)} ${lerp(718, 704, vs)} -58 ${lerp(704, 692, vs)} Z`;

      const ladD =
        `M ${lerp(138, 134, vs)} ${lerp(492, 496, vs)} ` +
        `C ${lerp(142, 136, vs)} ${lerp(546, 536, vs)} ${lerp(148, 140, vs)} ${lerp(576, 566, vs)} ${lerp(156, 144, vs)} ${lerp(610, 594, vs)} ` +
        `C ${lerp(174, 162, vs)} ${lerp(678, 658, vs)} ${lerp(184, 174, vs)} ${lerp(718, 698, vs)} ${lerp(198, 186, vs)} ${lerp(752, 730, vs)}`;

      const diagD =
        `M ${lerp(152, 142, vs)} ${lerp(572, 562, vs)} ` +
        `C ${lerp(186, 172, vs)} ${lerp(584, 574, vs)} ${lerp(226, 208, vs)} ${lerp(600, 592, vs)} ${lerp(264, 244, vs)} ${lerp(624, 616, vs)} ` +
        `M ${lerp(168, 156, vs)} ${lerp(648, 632, vs)} ` +
        `C ${lerp(204, 190, vs)} ${lerp(656, 642, vs)} ${lerp(238, 220, vs)} ${lerp(668, 654, vs)} ${lerp(272, 250, vs)} ${lerp(688, 672, vs)}`;

      const margD =
        `M ${lerp(142, 136, vs)} ${lerp(544, 538, vs)} ` +
        `C ${lerp(102, 98, vs)} ${lerp(560, 554, vs)} ${lerp(54, 52, vs)} ${lerp(576, 570, vs)} ${lerp(14, 14, vs)} ${lerp(598, 590, vs)} ` +
        `M ${lerp(156, 144, vs)} ${lerp(612, 596, vs)} ` +
        `C ${lerp(118, 108, vs)} ${lerp(626, 612, vs)} ${lerp(78, 72, vs)} ${lerp(640, 626, vs)} ${lerp(34, 32, vs)} ${lerp(658, 644, vs)}`;

      const wallD =
        `M ${lerp(178, 170, vs)} ${lerp(518, 522, vs)} ` +
        `C ${lerp(218, 204, vs)} ${lerp(508, 514, vs)} ${lerp(250, 232, vs)} ${lerp(516, 522, vs)} ${lerp(268, 248, vs)} ${lerp(532, 538, vs)} ` +
        `C ${lerp(288, 262, vs)} ${lerp(552, 556, vs)} ${lerp(290, 264, vs)} ${lerp(582, 580, vs)} ${lerp(284, 258, vs)} ${lerp(614, 608, vs)} ` +
        `C ${lerp(282, 258, vs)} ${lerp(666, 650, vs)} ${lerp(264, 244, vs)} ${lerp(714, 692, vs)} ${lerp(238, 224, vs)} ${lerp(742, 718, vs)} ` +
        `C ${lerp(222, 208, vs)} ${lerp(718, 696, vs)} ${lerp(206, 192, vs)} ${lerp(672, 654, vs)} ${lerp(192, 180, vs)} ${lerp(622, 604, vs)} ` +
        `C ${lerp(182, 172, vs)} ${lerp(586, 572, vs)} ${lerp(176, 168, vs)} ${lerp(552, 546, vs)} ${lerp(178, 170, vs)} ${lerp(518, 522, vs)} Z`;

      const avD =
        `M ${lerp(124, 122, vs)} ${lerp(494, 500, vs)} C ${lerp(168, 164, vs)} ${lerp(482, 490, vs)} ${lerp(222, 216, vs)} ${lerp(486, 494, vs)} ${lerp(262, 254, vs)} ${lerp(504, 512, vs)} ` +
        `M -38 ${lerp(518, 524, vs)} C ${lerp(12, 10, vs)} ${lerp(502, 510, vs)} ${lerp(68, 64, vs)} ${lerp(494, 502, vs)} ${lerp(114, 110, vs)} ${lerp(492, 498, vs)}`;

      setAttr(els.rvPath, 'd', rvD, 'rvD');
      setAttr(els.lvPath, 'd', lvD, 'lvD');
      setAttr(els.heartCore, 'd', coreD, 'coreD');
      setAttr(els.lad, 'd', ladD, 'ladD');
      setAttr(els.diag, 'd', diagD, 'diagD');
      setAttr(els.marg, 'd', margD, 'margD');
      setAttr(els.lvWallHint, 'd', wallD, 'wallD');
      setAttr(els.avGroove, 'd', avD, 'avD');

      // Atrial kick (precedes ventricular systole) + subtle AV plane descent
      const avDrop = (vs * 5.5).toFixed(1);
      const aSx = (1 - 0.085 * as).toFixed(3);
      const aSy = (1 - 0.045 * as).toFixed(3);
      setAttr(els.atriumL, 'transform', `translate(226 492) translate(0 ${avDrop}) scale(${aSx} ${aSy}) translate(-226 -492)`, 'atL');
      setAttr(els.atriumR, 'transform', `translate(64 496) translate(0 ${avDrop}) scale(${aSx} ${aSy}) translate(-64 -496)`, 'atR');

      // Aortic arch Windkessel recoil (lags behind ventricular peak)
      const aoSx = (1 + 0.028 * ao).toFixed(3);
      const aoSy = (1 + 0.018 * ao).toFixed(3);
      setAttr(els.aorta, 'transform', `translate(142 406) scale(${aoSx} ${aoSy}) translate(-142 -406)`, 'ao');

      // Ground shadow shifts gently with apex lift
      setAttr(els.shadow, 'rx', (158 - 11 * vs).toFixed(1), 'shRx');
      setAttr(els.shadow, 'ry', (12 - 1.2 * vs).toFixed(2), 'shRy');

      // Electrode tracks morphing LV epicardium
      const ex = 316 - 19 * vs;
      const ey = 550;
      setAttr(els.electrode, 'transform', `translate(${ex.toFixed(1)} ${ey})`, 'elTr');
      setAttr(els.electrodeCore, 'opacity', (0.22 + 0.78 * hc.pulseFlash).toFixed(2), 'elCore');

      if (hc.ringT >= 0) {
        const ringR = (13 + 17 * hc.ringT).toFixed(1);
        const ringOp = (0.9 * (1 - hc.ringT)).toFixed(2);
        setAttr(els.electrodeRing, 'r', ringR, 'ringR');
        setAttr(els.electrodeRing, 'opacity', ringOp, 'ringOp');
      } else {
        setAttr(els.electrodeRing, 'opacity', '0', 'ringOp');
      }

      // Flex cable from electrode to junction block
      const cx0 = (ex + 16).toFixed(1);
      const mid1 = (ex + 40).toFixed(1);
      const cableD = `M ${cx0} ${ey} C ${mid1} ${ey} 366 550 388 550`;
      setAttr(els.cableFlex, 'd', cableD, 'cbD');
      setAttr(els.cableFlexIn, 'd', cableD, 'cbDi');

      // Signal pulse travels down cable into all three film strips on every beat
      if (hc.wireT >= 0) {
        const w = hc.wireT;
        if (w < 0.42) {
          const u = w / 0.42;
          const px = (ex + 18) + (396 - (ex + 18)) * u;
          setAttr(els.pulseMain, 'cx', px.toFixed(1), 'pmX');
          setAttr(els.pulseMain, 'opacity', '0.95', 'pmO');
          for (let b = 0; b < 3; b++) {
            setAttr(els.pulseBranches[b], 'opacity', '0', `pbO${b}`);
          }
        } else {
          const u = (w - 0.42) / 0.58;
          setAttr(els.pulseMain, 'opacity', '0', 'pmO');
          const bOp = (1 - u * 0.65).toFixed(2);
          for (let b = 0; b < 3; b++) {
            const targetY = els.rows[b].centerY;
            let px = 396;
            let py = 550;
            if (b === 1) {
              px = 396 + (436 - 396) * u;
              py = 550;
            } else {
              const distV = Math.abs(targetY - 550);
              const distH = 40;
              const fracV = distV / (distV + distH);
              if (u < fracV) {
                const vu = u / fracV;
                px = 396;
                py = 550 + (targetY - 550) * vu;
              } else {
                const hu = (u - fracV) / (1 - fracV);
                px = 396 + 40 * hu;
                py = targetY;
              }
            }
            setAttr(els.pulseBranches[b], 'cx', px.toFixed(1), `pbX${b}`);
            setAttr(els.pulseBranches[b], 'cy', py.toFixed(1), `pbY${b}`);
            setAttr(els.pulseBranches[b], 'opacity', bOp, `pbO${b}`);
          }
        }
      } else {
        setAttr(els.pulseMain, 'opacity', '0', 'pmO');
        for (let b = 0; b < 3; b++) {
          setAttr(els.pulseBranches[b], 'opacity', '0', `pbO${b}`);
        }
      }

      // Continuous unscaled cursor sweep along common strip x-coordinate
      const u = (((safeT % SWEEP_CYCLE) + SWEEP_CYCLE) % SWEEP_CYCLE) / SWEEP_CYCLE;
      let cursorX = X_START;
      let cursorAlpha = 1;
      if (u <= 0.92) {
        cursorX = X_START + (X_END - X_START) * (u / 0.92);
        cursorAlpha = u < 0.04 ? u / 0.04 : 1;
      } else if (u <= 0.97) {
        cursorX = X_END;
        cursorAlpha = 1 - (u - 0.92) / 0.05;
      } else {
        cursorX = X_START;
        cursorAlpha = 0;
      }

      const bgOp = (0.52 + 0.36 * s2).toFixed(2);
      const bgFill = s2 > 0.35 ? 'var(--sk-pale-strong)' : 'var(--sk-pale)';

      for (let r = 0; r < els.rows.length; r++) {
        const row = els.rows[r];
        const rowW = clamp(cursorX - X_START, 0, row.endX - X_START);
        const wStr = rowW.toFixed(1);
        setAttr(row.sweepRect, 'width', wStr, `swR${r}`);
        setAttr(row.sweepBg, 'width', wStr, `swB${r}`);
        setAttr(row.sweepBg, 'opacity', bgOp, `swBO${r}`);
        setAttr(row.sweepBg, 'fill', bgFill, `swBF${r}`);

        const activeInRow = cursorX <= row.endX;
        const cx = clamp(cursorX, X_START, row.endX);
        const cStr = cx.toFixed(1);
        const cy = (row.baseY + ecgOffset(cx)).toFixed(1);
        const rowCursorOp = (activeInRow ? cursorAlpha : 0.22 * cursorAlpha).toFixed(2);

        setAttr(row.cursor, 'x1', cStr, `cx1${r}`);
        setAttr(row.cursor, 'x2', cStr, `cx2${r}`);
        setAttr(row.cursor, 'opacity', rowCursorOp, `co${r}`);
        setAttr(row.cursor, 'stroke', activeInRow ? 'var(--sk-accent)' : 'var(--sk-blue-line)', `cs${r}`);

        setAttr(row.cursorDot, 'cx', cStr, `dx${r}`);
        setAttr(row.cursorDot, 'cy', cy, `dy${r}`);
        setAttr(row.cursorDot, 'opacity', activeInRow ? cursorAlpha.toFixed(2) : '0', `do${r}`);

        if (row.plate) {
          const done = cursorX >= row.endX && u <= 0.96;
          setAttr(row.plate, 'stroke', done ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)', `plS${r}`);
          setAttr(row.plate, 'stroke-width', done ? '3.5' : '2.5', `plW${r}`);
        }

        // Step 2: successive beat markers & inter-beat interval brackets accumulate as cursor passes
        for (let i = 0; i < row.count; i++) {
          const bx = BEATS[i];
          const passed = smoothstep(bx - 6, bx + 10, cursorX);
          const mOp = (s2 * passed * cursorAlpha).toFixed(2);
          setAttr(row.ticks[i], 'opacity', (0.7 * s2 * passed * cursorAlpha).toFixed(2), `tk${r}_${i}`);
          setAttr(row.dots[i], 'opacity', mOp, `dt${r}_${i}`);

          if (Math.abs(cursorX - bx) < 18 && s2 > 0.1) {
            setAttr(row.dots[i], 'fill', 'var(--sk-accent)', `df${r}_${i}`);
          } else {
            setAttr(row.dots[i], 'fill', 'var(--sk-blue-mid)', `df${r}_${i}`);
          }

          if (i < row.count - 1) {
            const nextBx = BEATS[i + 1];
            const brPass = smoothstep(nextBx - 4, nextBx + 14, cursorX);
            setAttr(row.brackets[i], 'opacity', (s2 * brPass * cursorAlpha).toFixed(2), `br${r}_${i}`);
          }
        }
      }
    },

    dispose() {
      els = null;
      cache = {};
    },
  };
})());
