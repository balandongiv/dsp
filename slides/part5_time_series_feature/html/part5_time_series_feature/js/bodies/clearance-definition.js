(function () {
  'use strict';

  const NS = 'http://www.w3.org/2000/svg';
  const ID = 'clearance-definition';

  // Verified layout constants from scene.svg
  const BELT_Y = 616;
  const BELT_SPEED = 52;
  const TREAD_SPACING = 48;
  const ROLLER_R = 12;
  const ROLLER_XS = [
    98, 178, 258, 338, 418, 498, 578, 650,
    742, 794, 846,
    954, 1024, 1094, 1164, 1234,
    1342, 1412,
    1520, 1600, 1680, 1760, 1834,
  ];

  // Station 1: 8 slots of 44 px in [316, 668], scale 34 px per m/s^2
  const ST1_X0 = 316;
  const ST1_W = 352;
  const ST1_SLOT_W = 44;
  const ST1_SCALE_Y = 34;

  // Station 2: hydraulic square-root press centered at x=794
  const PRESS_X = 794;
  const PRESS_ANVIL_Y = 592;
  const PRESS_ENTRY_X = 742;
  const PRESS_EXIT_X = 846;
  const PRESS_MAX_DY = 38; // 518 + 38 = 556 => 36 px billet (half of 72 px)
  const PRESS_BASE_NEEDLE_ANGLE = 0;
  const PRESS_PEAK_NEEDLE_ANGLE = 104;

  // Station 3: 8 slots of 36 px in [950, 1238], scale 60 px per root unit
  const ST3_X0 = 950;
  const ST3_W = 288;
  const ST3_SLOT_W = 36;
  const ST3_CENTER_X = 1094;
  const ST3_SCALE_Y = 60;
  const SCREED_REST_Y = 586; // 616 - 0.5 * 60
  const SCREED_PARK_DY = -96; // parks at y=490

  // Station 4: real square 80x80 at (1346, 536..616) representing side 0.5
  const ST4_X0 = 1346;
  const ST4_Y0 = 536;
  const ST4_SIZE = 80;
  const ST4_CENTER_X = 1386;

  // Overhead rail & fraction/return coordinates
  const RAIL_Y = 438;
  const CHUTE_X = 1550;
  const BEZEL_X = 178;
  const BEZEL_Y = 548;

  // Single coordinate mapping functions
  function st1SlotX(slotIdx) {
    return ST1_X0 + (slotIdx + 0.5) * ST1_SLOT_W;
  }
  function st1Y(mag) {
    return BELT_Y - mag * ST1_SCALE_Y;
  }
  function st3SlotX(slotIdx) {
    return ST3_X0 + (slotIdx + 0.5) * ST3_SLOT_W;
  }
  function st3Y(rootVal) {
    return BELT_Y - rootVal * ST3_SCALE_Y;
  }

  // Math & easing helpers
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }
  function lerp(a, b, u) {
    return a + (b - a) * u;
  }
  function easeOutCubic(u) {
    const c = clamp(u, 0, 1);
    const inv = 1 - c;
    return 1 - inv * inv * inv;
  }
  function easeInOutQuad(u) {
    const c = clamp(u, 0, 1);
    return c < 0.5 ? 2 * c * c : 1 - Math.pow(-2 * c + 2, 2) / 2;
  }
  function easeOutBack(u) {
    const c = clamp(u, 0, 1);
    const c1 = 1.70158;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(c - 1, 3) + c1 * Math.pow(c - 1, 2);
  }
  function fmtTrimmed(v, decimals) {
    return v.toFixed(decimals).replace(/\.?0+$/, '');
  }

  function el(tag, attrs) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
    }
    return node;
  }

  function setAttr(node, name, val) {
    if (!node) return;
    const s = String(val);
    if (node.getAttribute(name) !== s) node.setAttribute(name, s);
  }

  function setText(node, val) {
    if (!node) return;
    const s = String(val);
    if (node.textContent !== s) node.textContent = s;
  }

  function readData() {
    const raw =
      typeof Signals !== 'undefined' && Array.isArray(Signals.B) ? Signals.B : [];
    const n = raw.length;
    const mags = new Array(n);
    const roots = new Array(n);
    let sumRoots = 0;
    let peak = 0;
    let nonzeroCount = 0;
    for (let i = 0; i < n; i++) {
      const m = Math.abs(Number(raw[i]) || 0);
      const r = Math.sqrt(m);
      mags[i] = m;
      roots[i] = r;
      sumRoots += r;
      if (m > peak) peak = m;
      if (r > 0) nonzeroCount++;
    }
    const meanRoot = n > 0 ? sumRoots / n : 0;
    const ref = meanRoot * meanRoot;
    const clearance = ref > 0 ? peak / ref : 0;
    return {
      hasData: n > 0,
      n,
      mags,
      roots,
      sumRoots,
      meanRoot,
      ref,
      peak,
      clearance,
      nonzeroCount,
      meanStr: n > 0 ? fmtTrimmed(meanRoot, 2) : '\u2013',
      refStr: n > 0 ? ref.toFixed(2) : '\u2013',
      peakStr: n > 0 ? (Number.isInteger(peak) ? String(peak) : peak.toFixed(1)) : '\u2013',
      ratioStr: n > 0 && ref > 0 ? clearance.toFixed(1) : '\u2013',
    };
  }

  // Persistent state cleared on dispose
  let state = null;

  function buildScene(api) {
    const slide = api && api.slide;
    if (!slide) return null;
    const q = (sel) => slide.querySelector(sel);

    const svg = q(`#${ID}-art`);
    if (!svg) return null;

    const data = readData();
    const n = data.n;

    const beltTreadsGroup = q(`#${ID}-belt-treads`);
    const beltRollersGroup = q(`#${ID}-belt-rollers`);
    const ratioBezelVal = q(`#${ID}-ratio-bezel-val`);
    const peakGuide = q(`#${ID}-peak-guide`);
    const st1Grid = q(`#${ID}-st1-grid`);
    const st1Stems = q(`#${ID}-st1-stems`);
    const st2Group = q(`#${ID}-st2`);
    const pressBilletGroup = q(`#${ID}-press-billet`);
    const pressNeedle = q(`#${ID}-press-needle`);
    const pressRam = q(`#${ID}-press-ram`);
    const st3Slots = q(`#${ID}-st3-slots`);
    const st3Bars = q(`#${ID}-st3-bars`);
    const meanFill = q(`#${ID}-mean-fill`);
    const meanBand = q(`#${ID}-mean-band`);
    const meanScreed = q(`#${ID}-mean-screed`);
    const meanPlate = q(`#${ID}-mean-plate`);
    const meanVal = q(`#${ID}-mean-val`);
    const st4Group = q(`#${ID}-st4`);
    const st4FillWrap = q(`#${ID}-st4-fill-wrap`);

    const createdNodes = [];
    const clearedGroups = [];
    const restoredTransforms = [];

    function trackClear(group) {
      if (group) clearedGroups.push(group);
    }

    // 1. Conveyor belt treads (single <g> shifted by modulo spacing)
    let treadsStrip = null;
    if (beltTreadsGroup) {
      trackClear(beltTreadsGroup);
      treadsStrip = el('g', { id: `${ID}-belt-treads-strip`, transform: 'translate(0 0)' });
      for (let x = -TREAD_SPACING; x <= 1920 + TREAD_SPACING; x += TREAD_SPACING) {
        treadsStrip.appendChild(
          el('rect', {
            x,
            y: 618,
            width: 11,
            height: 7,
            rx: 1.5,
            fill: 'var(--sk-blue-band)',
          })
        );
      }
      beltTreadsGroup.appendChild(treadsStrip);
    }

    // 2. Conveyor belt rollers
    const rollerInners = [];
    if (beltRollersGroup) {
      trackClear(beltRollersGroup);
      for (let i = 0; i < ROLLER_XS.length; i++) {
        const outer = el('g', { transform: `translate(${ROLLER_XS[i]} 642)` });
        const inner = el('g', { transform: 'rotate(0)' });
        inner.appendChild(el('use', { href: `#${ID}-roller-def` }));
        outer.appendChild(inner);
        beltRollersGroup.appendChild(outer);
        rollerInners.push(inner);
      }
    }

    // 3. Station 1 grid dividers & subtle active slot highlight
    let st1ActiveSlot = null;
    if (st1Grid) {
      trackClear(st1Grid);
      st1ActiveSlot = el('rect', {
        id: `${ID}-st1-active-slot`,
        x: ST1_X0 + (Math.max(n, 1) - 1) * ST1_SLOT_W,
        y: 470,
        width: ST1_SLOT_W,
        height: BELT_Y - 470,
        fill: 'var(--sk-accent-soft)',
        opacity: 0,
      });
      st1Grid.appendChild(st1ActiveSlot);
      for (let k = 1; k < 8; k++) {
        const gx = ST1_X0 + k * ST1_SLOT_W;
        st1Grid.appendChild(
          el('line', {
            x1: gx,
            y1: 470,
            x2: gx,
            y2: BELT_Y,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': 2,
          })
        );
      }
    }

    // 4. Station 1 stems (primary + clone set for seamless period-8 scroll in Step 3)
    const st1Primary = [];
    const st1Clones = [];
    function buildStemItem(mag, isClone, idx) {
      const g = el('g', {
        transform: 'translate(0 0)',
        opacity: 0,
      });
      let line = null;
      let dot = null;
      if (mag > 0) {
        const topY = st1Y(mag);
        line = el('line', {
          x1: 0,
          y1: BELT_Y,
          x2: 0,
          y2: topY,
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 8,
          'stroke-linecap': 'round',
        });
        dot = el('circle', {
          cx: 0,
          cy: topY,
          r: 9.5,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        });
        g.appendChild(line);
        g.appendChild(el('circle', { cx: 0, cy: BELT_Y, r: 4, fill: 'var(--sk-navy)' }));
        g.appendChild(dot);
      } else {
        dot = el('circle', {
          cx: 0,
          cy: st1Y(0),
          r: 8.5,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 3.5,
        });
        g.appendChild(dot);
      }
      g.setAttribute('data-idx', String(isClone ? idx + n : idx));
      return { g, line, dot, mag };
    }
    if (st1Stems && data.hasData) {
      trackClear(st1Stems);
      for (let i = 0; i < n; i++) {
        const p = buildStemItem(data.mags[i], false, i);
        st1Stems.appendChild(p.g);
        st1Primary.push(p);
      }
      for (let i = 0; i < n; i++) {
        const c = buildStemItem(data.mags[i], true, i);
        st1Stems.appendChild(c.g);
        st1Clones.push(c);
      }
    }

    // 5. Hydraulic piston rod inserted directly behind #clearance-definition-press-ram
    let pressRod = null;
    if (st2Group && pressRam) {
      pressRod = el('rect', {
        id: `${ID}-press-rod`,
        x: 786,
        y: 468,
        width: 16,
        height: 12,
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.8,
      });
      st2Group.insertBefore(pressRod, pressRam);
      createdNodes.push(pressRod);
    }

    // 6. Die billet & anvil pressure pad inside #clearance-definition-press-billet (behind ram)
    let dieBilletRect = null;
    let dieWaferRect = null;
    let dieFlashPad = null;
    if (pressBilletGroup) {
      trackClear(pressBilletGroup);
      dieFlashPad = el('rect', {
        x: 748,
        y: PRESS_ANVIL_Y - 5,
        width: 92,
        height: 5,
        rx: 2,
        fill: 'var(--sk-accent)',
        opacity: 0,
      });
      dieBilletRect = el('rect', {
        x: PRESS_X - 22,
        y: PRESS_ANVIL_Y - 72,
        width: 44,
        height: 72,
        rx: 4,
        fill: 'var(--sk-accent-soft)',
        stroke: 'var(--sk-accent)',
        'stroke-width': 3.5,
        opacity: 0,
      });
      dieWaferRect = el('rect', {
        x: PRESS_X - 18,
        y: PRESS_ANVIL_Y - 12,
        width: 36,
        height: 12,
        rx: 3,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 2.5,
        'stroke-dasharray': '4 3',
        opacity: 0,
      });
      pressBilletGroup.appendChild(dieFlashPad);
      pressBilletGroup.appendChild(dieBilletRect);
      pressBilletGroup.appendChild(dieWaferRect);
    }

    // 7. Station 3 slot dividers
    if (st3Slots) {
      trackClear(st3Slots);
      for (let k = 1; k < 8; k++) {
        const sx = ST3_X0 + k * ST3_SLOT_W;
        st3Slots.appendChild(
          el('line', {
            x1: sx,
            y1: 486,
            x2: sx,
            y2: BELT_Y,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': 2,
          })
        );
      }
    }

    // 8. Station 3 root bars (two nonzero tall bars + six hollow empty zero seats)
    const st3BarItems = [];
    if (st3Bars && data.hasData) {
      trackClear(st3Bars);
      for (let i = 0; i < n; i++) {
        const r = data.roots[i];
        if (r > 0) {
          const h = r * ST3_SCALE_Y;
          const w = 30;
          const rect = el('rect', {
            x: st3SlotX(i) - w / 2,
            y: st3Y(r),
            width: w,
            height: h,
            rx: 3,
            fill: 'var(--sk-blue-mid)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 2.5,
            opacity: 0,
          });
          st3Bars.appendChild(rect);
          st3BarItems.push({ idx: i, root: r, h, rect, isZero: false });
        } else {
          const rect = el('rect', {
            x: st3SlotX(i) - 13,
            y: BELT_Y - 16,
            width: 26,
            height: 14,
            rx: 3,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-blue-line)',
            'stroke-width': 2.2,
            'stroke-dasharray': '4 3',
            opacity: 0,
          });
          st3Bars.appendChild(rect);
          st3BarItems.push({ idx: i, root: 0, h: 14, rect, isZero: true });
        }
      }
    }

    // 9. Station 4 fill handling (non-destructive if SVG already holds rects inside st4-fill-wrap)
    let st4Mode = 'empty';
    let st4SingleRect = null;
    let st4Scaler = null;
    if (st4FillWrap) {
      const existing = Array.prototype.slice.call(st4FillWrap.children);
      if (existing.length === 1 && existing[0].tagName.toLowerCase() === 'rect') {
        st4Mode = 'single';
        st4SingleRect = existing[0];
      } else if (existing.length >= 1) {
        st4Mode = 'group';
        st4Scaler = el('g', {
          id: `${ID}-st4-scaler`,
          transform: `translate(${ST4_X0} ${BELT_Y}) scale(0 0) translate(${-ST4_X0} ${-BELT_Y})`,
        });
        for (let i = 0; i < existing.length; i++) st4Scaler.appendChild(existing[i]);
        st4FillWrap.appendChild(st4Scaler);
      } else {
        st4Mode = 'created';
        st4SingleRect = el('rect', {
          x: ST4_X0,
          y: BELT_Y,
          width: 0,
          height: 0,
          fill: 'var(--sk-pale-strong)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 3.5,
          opacity: 0,
        });
        st4FillWrap.appendChild(st4SingleRect);
        createdNodes.push(st4SingleRect);
      }
    }

    const st4AreaText = q(`#${ID}-area-val`);

    const matchedTrolley = q(`#${ID}-peak-trolley`);
    const peakBadge = q(`#${ID}-peak-badge`);
    const trolleyRestCx = data.hasData ? st1SlotX(data.mags.indexOf(data.peak)) : PRESS_X;
    const hasRailObject = Boolean(matchedTrolley);
    if (matchedTrolley) restoredTransforms.push([matchedTrolley, matchedTrolley.getAttribute('transform')]);

    // 10. Dynamic transit layer (billets on belt, side ribbon St.3->St.4, peak/area/ratio packets)
    const transitLayer = el('g', { id: `${ID}-transit-layer` });
    svg.appendChild(transitLayer);
    createdNodes.push(transitLayer);

    // Belt-traveling billet pool (one per sample so zero creation in draw)
    const beltTokens = [];
    for (let i = 0; i < n; i++) {
      const mag = data.mags[i];
      const tok = el('rect', {
        x: 0,
        y: BELT_Y,
        width: mag > 0 ? 28 : 22,
        height: 0,
        rx: 3,
        fill: mag > 0 ? 'var(--sk-accent-soft)' : 'var(--sk-card)',
        stroke: mag > 0 ? 'var(--sk-accent)' : 'var(--sk-blue-line)',
        'stroke-width': mag > 0 ? 3 : 2.2,
        opacity: 0,
      });
      if (mag === 0) tok.setAttribute('stroke-dasharray', '4 3');
      transitLayer.appendChild(tok);
      beltTokens.push({ rect: tok, mag, root: data.roots[i] });
    }

    // Side 0.5 transfer bar St.3 -> St.4
    const sideRibbon = el('rect', {
      id: `${ID}-side-ribbon`,
      x: 1238,
      y: SCREED_REST_Y,
      width: 10,
      height: 30,
      rx: 3,
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.5,
      opacity: 0,
    });
    transitLayer.appendChild(sideRibbon);

    // Traveling square outline glow while growing in St.4
    const st4GrowFrame = el('rect', {
      id: `${ID}-st4-grow-frame`,
      x: ST4_X0,
      y: BELT_Y,
      width: 0,
      height: 0,
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': 4,
      opacity: 0,
    });
    transitLayer.appendChild(st4GrowFrame);

    // Peak "4" packet on overhead rail (only if no existing matched trolley or rail object)
    let peakPacket = null;
    if (!hasRailObject && data.hasData) {
      peakPacket = el('g', {
        id: `${ID}-peak-packet`,
        transform: `translate(492 ${RAIL_Y})`,
        opacity: 0,
      });
      peakPacket.appendChild(
        el('rect', {
          x: -30,
          y: -24,
          width: 60,
          height: 48,
          rx: 10,
          fill: 'var(--sk-accent-soft)',
          stroke: 'var(--sk-accent)',
          'stroke-width': 4,
        })
      );
      const pkTxt = el('text', {
        x: 0,
        y: 14,
        'font-family': 'inherit',
        'font-size': 40,
        'font-weight': 650,
        'text-anchor': 'middle',
        fill: 'var(--sk-navy)',
      });
      pkTxt.textContent = data.peakStr;
      peakPacket.appendChild(pkTxt);
      transitLayer.appendChild(peakPacket);
    }

    // Traveling area copy from St.4 along belt toward fraction denominator (x=1550)
    const areaPacket = el('rect', {
      id: `${ID}-area-packet`,
      x: ST4_X0 + 18,
      y: BELT_Y - 44,
      width: 44,
      height: 44,
      rx: 4,
      fill: 'var(--sk-accent-soft)',
      stroke: 'var(--sk-accent)',
      'stroke-width': 3.5,
      opacity: 0,
    });
    transitLayer.appendChild(areaPacket);

    // Returning ratio packet ("16.0") gliding along rail back to bezel beside B (x=178)
    const returnPacket = el('g', {
      id: `${ID}-return-packet`,
      transform: `translate(${CHUTE_X} ${RAIL_Y})`,
      opacity: 0,
    });
    returnPacket.appendChild(
      el('rect', {
        x: -58,
        y: -27,
        width: 116,
        height: 54,
        rx: 11,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-accent)',
        'stroke-width': 4,
      })
    );
    const retTxt = el('text', {
      x: 0,
      y: 15,
      'font-family': 'inherit',
      'font-size': 40,
      'font-weight': 650,
      'text-anchor': 'middle',
      fill: 'var(--sk-navy)',
    });
    retTxt.textContent = data.ratioStr;
    returnPacket.appendChild(retTxt);
    transitLayer.appendChild(returnPacket);

    return {
      data,
      svg,
      step: 1,
      treadsStrip,
      rollerInners,
      ratioBezelVal,
      peakGuide,
      st1ActiveSlot,
      st1Primary,
      st1Clones,
      pressRod,
      pressRam,
      pressNeedle,
      dieBilletRect,
      dieWaferRect,
      dieFlashPad,
      st3BarItems,
      meanFill,
      meanBand,
      meanScreed,
      meanPlate,
      meanVal,
      st4Mode,
      st4SingleRect,
      st4Scaler,
      st4AreaText,
      matchedTrolley,
      trolleyRestCx,
      peakBadge,
      sideValue: q(`#${ID}-side-val`),
      fracNum: q(`#${ID}-frac-num`),
      fracDen: q(`#${ID}-frac-den`),
      fracRes: q(`#${ID}-frac-res`),
      beltTokens,
      sideRibbon,
      st4GrowFrame,
      peakPacket,
      areaPacket,
      returnPacket,
      createdNodes,
      clearedGroups,
      restoredTransforms,
      hasScrolled: false,
      scrollOffset: 0,
    };
  }

  function setStemStyle(item, active) {
    if (!item || !item.dot) return;
    if (item.mag > 0) {
      setAttr(item.line, 'stroke', active ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
      setAttr(item.dot, 'fill', active ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setAttr(item.dot, 'stroke', 'var(--sk-navy)');
    } else {
      setAttr(item.dot, 'stroke', active ? 'var(--sk-blue-mid)' : 'var(--sk-blue-line)');
      setAttr(item.dot, 'stroke-width', active ? 4 : 3.5);
    }
  }

  function hideAllTransit(s) {
    for (let i = 0; i < s.beltTokens.length; i++) {
      setAttr(s.beltTokens[i].rect, 'opacity', 0);
    }
    setAttr(s.dieBilletRect, 'opacity', 0);
    setAttr(s.dieWaferRect, 'opacity', 0);
    setAttr(s.dieFlashPad, 'opacity', 0);
    setAttr(s.sideRibbon, 'opacity', 0);
    setAttr(s.st4GrowFrame, 'opacity', 0);
    if (s.peakPacket) setAttr(s.peakPacket, 'opacity', 0);
    setAttr(s.areaPacket, 'opacity', 0);
    setAttr(s.returnPacket, 'opacity', 0);
  }

  function updateSt4Square(s, progress, highlightActive) {
    const p = clamp(progress, 0, 1);
    const sz = ST4_SIZE * p;
    const x = ST4_X0;
    const y = BELT_Y - sz;

    if (s.st4Mode === 'single' || s.st4Mode === 'created') {
      setAttr(s.st4SingleRect, 'x', x.toFixed(1));
      setAttr(s.st4SingleRect, 'y', y.toFixed(1));
      setAttr(s.st4SingleRect, 'width', sz.toFixed(1));
      setAttr(s.st4SingleRect, 'height', sz.toFixed(1));
      setAttr(s.st4SingleRect, 'opacity', p > 0.01 ? 1 : 0);
    } else if (s.st4Mode === 'group' && s.st4Scaler) {
      setAttr(
        s.st4Scaler,
        'transform',
        `translate(${ST4_X0} ${BELT_Y}) scale(${p.toFixed(3)} ${p.toFixed(3)}) translate(${-ST4_X0} ${-BELT_Y})`
      );
      setAttr(s.st4Scaler, 'opacity', p > 0.01 ? 1 : 0);
    }

    if (highlightActive && p > 0.02) {
      setAttr(s.st4GrowFrame, 'x', x.toFixed(1));
      setAttr(s.st4GrowFrame, 'y', y.toFixed(1));
      setAttr(s.st4GrowFrame, 'width', sz.toFixed(1));
      setAttr(s.st4GrowFrame, 'height', sz.toFixed(1));
      setAttr(s.st4GrowFrame, 'opacity', p < 0.99 ? 1 : 0);
    } else {
      setAttr(s.st4GrowFrame, 'opacity', 0);
    }

    setText(s.sideValue, p >= 0.98 ? s.data.meanStr : '–');
    if (s.st4AreaText) {
      setText(s.st4AreaText, p >= 0.98 ? s.data.refStr : '\u2013');
    }
  }

  function updatePressHardware(s, ramDy, needleDeg) {
    setAttr(s.pressRam, 'transform', `translate(0 ${ramDy.toFixed(2)})`);
    if (s.pressRod) {
      setAttr(s.pressRod, 'height', (12 + ramDy).toFixed(2));
    }
    setAttr(s.pressNeedle, 'transform', `rotate(${needleDeg.toFixed(1)} 885 482)`);
  }

  function updateMeanVisuals(s, showFill, x, y, w, h, screedY, plateOpacity, valText) {
    setAttr(s.meanFill, 'opacity', showFill ? 1 : 0);
    setAttr(s.meanBand, 'opacity', showFill ? 1 : 0);
    if (showFill) {
      setAttr(s.meanFill, 'x', x.toFixed(1));
      setAttr(s.meanFill, 'y', y.toFixed(1));
      setAttr(s.meanFill, 'width', Math.max(0, w).toFixed(1));
      setAttr(s.meanFill, 'height', Math.max(0, h).toFixed(1));
      setAttr(s.meanBand, 'x', x.toFixed(1));
      setAttr(s.meanBand, 'y', y.toFixed(1));
      setAttr(s.meanBand, 'width', Math.max(0, w).toFixed(1));
      setAttr(s.meanBand, 'height', Math.min(7, Math.max(0, h)).toFixed(1));
    }
    const screedDy = screedY - SCREED_REST_Y;
    setAttr(s.meanScreed, 'transform', `translate(0 ${screedDy.toFixed(2)})`);
    setAttr(s.meanPlate, 'opacity', plateOpacity.toFixed(2));
    setAttr(s.meanVal, 'opacity', plateOpacity.toFixed(2));
    setText(s.meanVal, valText);
  }

  // Render the conveyor feed sweep (used by Steps 1 and 4)
  function renderFeedPhase(s, localT, cfg, globalT, fadeMul) {
    const { n, mags, roots } = s.data;
    const { beatDur, slideDur, tLeave, tInPress, pressDur, tArriveSt3 } = cfg;

    // 1. Station 1 rolling left-shift window (data visible right at localT = 0)
    const kNow = Math.min(n - 1, Math.floor(localT / beatDur));
    const beatFrac = clamp((localT - kNow * beatDur) / slideDur, 0, 1);
    const activeFloat =
      localT >= n * beatDur
        ? n
        : kNow + (kNow === 0 ? lerp(0.38, 1, easeOutCubic(beatFrac)) : easeOutCubic(beatFrac));

    for (let i = 0; i < n; i++) {
      const item = s.st1Primary[i];
      if (i > kNow && localT < n * beatDur) {
        setAttr(item.g, 'opacity', 0);
      } else {
        const slot = n + i - activeFloat;
        const x = st1SlotX(slot);
        setAttr(item.g, 'transform', `translate(${x.toFixed(1)} 0)`);
        setAttr(item.g, 'opacity', fadeMul.toFixed(2));
        const isFresh = localT < n * beatDur && i === kNow && mags[i] > 0;
        setStemStyle(item, isFresh);
      }
      if (s.st1Clones[i]) setAttr(s.st1Clones[i].g, 'opacity', 0);
    }

    // Active entry slot highlight in Station 1
    if (s.st1ActiveSlot) {
      const showSlot = localT < n * beatDur ? 0.42 * fadeMul : 0;
      setAttr(s.st1ActiveSlot, 'opacity', showSlot.toFixed(2));
    }

    // 2. Conveyor billets -> Hydraulic Press -> Station 3 roots
    let ramDy = Math.sin(globalT * 2.2) * 0.9;
    let needleDeg = PRESS_BASE_NEEDLE_ANGLE + Math.sin(globalT * 2.6) * 2.0;
    let dieBusy = false;

    for (let i = 0; i < n; i++) {
      const dtS = localT - i * beatDur;
      const mag = mags[i];
      const root = roots[i];
      const tok = s.beltTokens[i];
      const barItem = s.st3BarItems[i];
      const targetX = st3SlotX(i);

      if (dtS < tLeave) {
        // Not departed St.1 yet
        setAttr(tok.rect, 'opacity', 0);
        setAttr(barItem.rect, 'opacity', 0);
      } else if (dtS < tInPress) {
        // Riding belt from St.1 exit (668) to Press entry (794)
        const u = clamp((dtS - tLeave) / (tInPress - tLeave), 0, 1);
        const cx = lerp(668, PRESS_X, easeInOutQuad(u));
        const h = mag > 0 ? lerp(136, 72, u) : 12;
        const w = mag > 0 ? lerp(14, 34, u) : 22;
        const bottomY = cx < PRESS_ENTRY_X ? BELT_Y : lerp(BELT_Y, PRESS_ANVIL_Y, clamp((cx - PRESS_ENTRY_X) / 34, 0, 1));
        setAttr(tok.rect, 'x', (cx - w / 2).toFixed(1));
        setAttr(tok.rect, 'y', (bottomY - h).toFixed(1));
        setAttr(tok.rect, 'width', w.toFixed(1));
        setAttr(tok.rect, 'height', h.toFixed(1));
        setAttr(tok.rect, 'fill', mag > 0 ? 'var(--sk-accent-soft)' : 'var(--sk-card)');
        setAttr(tok.rect, 'stroke', mag > 0 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        setAttr(tok.rect, 'opacity', fadeMul.toFixed(2));
        setAttr(barItem.rect, 'opacity', 0);
      } else if (dtS < tInPress + pressDur) {
        // Inside hydraulic press die recess (behind ram)
        dieBusy = true;
        setAttr(tok.rect, 'opacity', 0);
        setAttr(barItem.rect, 'opacity', 0);
        const pu = clamp((dtS - tInPress) / pressDur, 0, 1);

        if (mag > 0) {
          let squash = 0;
          if (pu < 0.14) {
            squash = 0;
            ramDy = lerp(0, 2, pu / 0.14);
          } else if (pu < 0.54) {
            const k = easeInOutQuad((pu - 0.14) / 0.4);
            squash = k;
            ramDy = PRESS_MAX_DY * k;
            needleDeg = lerp(0, PRESS_PEAK_NEEDLE_ANGLE, k);
          } else if (pu < 0.72) {
            squash = 1;
            ramDy = PRESS_MAX_DY + Math.sin(globalT * 28) * 0.6;
            needleDeg = PRESS_PEAK_NEEDLE_ANGLE + Math.sin(globalT * 22) * 2;
          } else {
            squash = 1;
            const k = easeOutCubic((pu - 0.72) / 0.28);
            ramDy = PRESS_MAX_DY * (1 - k);
            needleDeg = PRESS_PEAK_NEEDLE_ANGLE * (1 - k);
          }
          const h = lerp(72, 36, squash);
          const w = lerp(44, 52, squash * 0.65);
          setAttr(s.dieBilletRect, 'x', (PRESS_X - w / 2).toFixed(1));
          setAttr(s.dieBilletRect, 'y', (PRESS_ANVIL_Y - h).toFixed(1));
          setAttr(s.dieBilletRect, 'width', w.toFixed(1));
          setAttr(s.dieBilletRect, 'height', h.toFixed(1));
          setAttr(s.dieBilletRect, 'opacity', fadeMul.toFixed(2));
          setAttr(s.dieFlashPad, 'opacity', (pu >= 0.45 && pu <= 0.72 ? 0.9 * fadeMul : 0).toFixed(2));
          setAttr(s.dieWaferRect, 'opacity', 0);
        } else {
          // Zero sample: light check tap, empty wafer passes through
          const tap = Math.sin(pu * Math.PI);
          ramDy = 5 * tap;
          needleDeg = 10 * tap;
          setAttr(s.dieWaferRect, 'opacity', fadeMul.toFixed(2));
          setAttr(s.dieBilletRect, 'opacity', 0);
          setAttr(s.dieFlashPad, 'opacity', 0);
        }
      } else if (dtS < tArriveSt3) {
        // Exiting Press along belt to Station 3 exact slot
        const u = clamp((dtS - (tInPress + pressDur)) / (tArriveSt3 - (tInPress + pressDur)), 0, 1);
        const cx = lerp(PRESS_X, targetX, easeInOutQuad(u));
        const bottomY = cx < PRESS_EXIT_X ? PRESS_ANVIL_Y : lerp(PRESS_ANVIL_Y, BELT_Y, clamp((cx - PRESS_EXIT_X) / 40, 0, 1));
        const h = mag > 0 ? lerp(36, root * ST3_SCALE_Y, easeInOutQuad(u)) : 14;
        const w = mag > 0 ? lerp(34, 30, u) : 26;
        setAttr(tok.rect, 'x', (cx - w / 2).toFixed(1));
        setAttr(tok.rect, 'y', (bottomY - h).toFixed(1));
        setAttr(tok.rect, 'width', w.toFixed(1));
        setAttr(tok.rect, 'height', h.toFixed(1));
        setAttr(tok.rect, 'fill', mag > 0 ? 'var(--sk-blue-mid)' : 'var(--sk-card)');
        setAttr(tok.rect, 'stroke', mag > 0 ? 'var(--sk-navy)' : 'var(--sk-blue-line)');
        setAttr(tok.rect, 'opacity', fadeMul.toFixed(2));
        setAttr(barItem.rect, 'opacity', 0);
      } else {
        // Seated in Station 3 slot
        setAttr(tok.rect, 'opacity', 0);
        if (!barItem.isZero) {
          setAttr(barItem.rect, 'x', (targetX - 15).toFixed(1));
          setAttr(barItem.rect, 'y', st3Y(root).toFixed(1));
          setAttr(barItem.rect, 'width', 30);
          setAttr(barItem.rect, 'height', (root * ST3_SCALE_Y).toFixed(1));
          setAttr(barItem.rect, 'rx', 3);
          setAttr(barItem.rect, 'fill', 'var(--sk-blue-mid)');
          setAttr(barItem.rect, 'opacity', fadeMul.toFixed(2));
        } else {
          setAttr(barItem.rect, 'x', (targetX - 13).toFixed(1));
          setAttr(barItem.rect, 'y', (BELT_Y - 16).toFixed(1));
          setAttr(barItem.rect, 'opacity', fadeMul.toFixed(2));
        }
      }
    }

    if (!dieBusy) {
      setAttr(s.dieBilletRect, 'opacity', 0);
      setAttr(s.dieWaferRect, 'opacity', 0);
      setAttr(s.dieFlashPad, 'opacity', 0);
    }
    updatePressHardware(s, ramDy, needleDeg);
  }

  function showSeatedSt1(s, scrollOffset, highlightPeaks, fadeMul) {
    const { n, mags } = s.data;
    const off = ((scrollOffset % n) + n) % n;
    for (let i = 0; i < n; i++) {
      const slot = i - off;
      const x1 = st1SlotX(slot);
      setAttr(s.st1Primary[i].g, 'transform', `translate(${x1.toFixed(1)} 0)`);
      setAttr(s.st1Primary[i].g, 'opacity', fadeMul.toFixed(2));
      setStemStyle(s.st1Primary[i], highlightPeaks && mags[i] > 0);

      const x2 = st1SlotX(slot + n);
      if (off > 0.001) {
        setAttr(s.st1Clones[i].g, 'transform', `translate(${x2.toFixed(1)} 0)`);
        setAttr(s.st1Clones[i].g, 'opacity', fadeMul.toFixed(2));
        setStemStyle(s.st1Clones[i], highlightPeaks && mags[i] > 0);
      } else {
        setAttr(s.st1Clones[i].g, 'opacity', 0);
      }
    }
    if (s.st1ActiveSlot) setAttr(s.st1ActiveSlot, 'opacity', 0);
  }

  // Exact conservation-of-area leveling for Station 3
  function renderJoinAndLevel(s, pJoin, pLevel, globalT, fadeMul) {
    const { n, sumRoots, meanRoot, nonzeroCount } = s.data;
    const breathe = pLevel >= 1 ? Math.sin(globalT * 2.4) * 0.9 : 0;

    // Empty zero seats stay subtly visible so students see why the average drops
    let nzSeen = 0;
    const startH = nonzeroCount > 0 ? (sumRoots / nonzeroCount) * ST3_SCALE_Y : 0;
    const targetH = meanRoot * ST3_SCALE_Y;
    const totalAreaPx = sumRoots * ST3_SCALE_Y * ST3_SLOT_W;
    const joinedW = nonzeroCount * ST3_SLOT_W;
    const joinedLeft = ST3_CENTER_X - joinedW / 2;

    for (let i = 0; i < s.st3BarItems.length; i++) {
      const item = s.st3BarItems[i];
      if (item.isZero) {
        const seatOp = lerp(1, 0.42, pLevel) * fadeMul;
        setAttr(item.rect, 'x', (st3SlotX(item.idx) - 13).toFixed(1));
        setAttr(item.rect, 'y', (BELT_Y - 16).toFixed(1));
        setAttr(item.rect, 'opacity', seatOp.toFixed(2));
      } else {
        if (pLevel > 0.03) {
          setAttr(item.rect, 'opacity', 0);
        } else {
          const j = easeInOutQuad(pJoin);
          const w = lerp(30, ST3_SLOT_W, j);
          const xStart = st3SlotX(item.idx) - 15;
          const xTarget = joinedLeft + nzSeen * ST3_SLOT_W;
          const x = lerp(xStart, xTarget, j);
          const h = item.root * ST3_SCALE_Y;
          setAttr(item.rect, 'x', x.toFixed(1));
          setAttr(item.rect, 'y', (BELT_Y - h).toFixed(1));
          setAttr(item.rect, 'width', w.toFixed(1));
          setAttr(item.rect, 'height', h.toFixed(1));
          setAttr(item.rect, 'rx', (3 * (1 - j)).toFixed(1));
          setAttr(item.rect, 'fill', pJoin > 0.02 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
          setAttr(item.rect, 'opacity', fadeMul.toFixed(2));
        }
        nzSeen++;
      }
    }

    if (pLevel <= 0.03) {
      // Screed parks above basin until bars join; dim plate during merge so joined column is unobstructed
      const screedY = lerp(BELT_Y + SCREED_PARK_DY - 26, BELT_Y - startH, easeInOutQuad(pJoin));
      const plateOp = pJoin > 0.15 ? lerp(1, 0.12, clamp((pJoin - 0.15) / 0.35, 0, 1)) : 1;
      updateMeanVisuals(s, false, 0, BELT_Y, 0, 0, screedY, plateOp * fadeMul, '\u2013');
    } else {
      const lv = easeInOutQuad(pLevel);
      const h = lerp(startH, targetH, lv);
      const w = h > 1 ? Math.min(ST3_W, totalAreaPx / h) : ST3_W;
      const x = ST3_CENTER_X - w / 2;
      const y = BELT_Y - h + (pLevel >= 1 ? breathe : 0);
      const fillH = Math.max(0, h - (pLevel >= 1 ? breathe : 0));
      const screedY = BELT_Y - h + (pLevel >= 1 ? breathe : 0);
      // Plate returns clearly once screed passes below y=560
      const plateOp = pLevel < 0.72 ? 0.12 : easeOutCubic(clamp((pLevel - 0.72) / 0.25, 0, 1));
      const showVal = pLevel >= 0.85 ? s.data.meanStr : '\u2013';
      updateMeanVisuals(s, true, x, y, w, fillH, screedY, plateOp * fadeMul, showVal);
    }
  }

  function renderPeakAndReturn(s, pPeak, pArea, pReturn, globalT, fadeMul) {
    setText(s.fracNum, pPeak >= 1 ? s.data.peakStr : '–');
    setText(s.fracDen, pArea >= 1 ? s.data.refStr : '–');
    setText(s.fracRes, pPeak >= 1 && pArea >= 1 ? s.data.ratioStr : '–');
    setAttr(s.peakBadge, 'opacity', pPeak > 0 && pPeak < 0.94 ? fadeMul : 0);

    // Overhead trolley or created peak "4" packet
    if (pPeak > 0 && pPeak < 1) {
      const u = easeInOutQuad(pPeak);
      let px = lerp(s.trolleyRestCx, CHUTE_X, u);
      let py = RAIL_Y;
      if (pPeak < 0.12) {
        py = lerp(480, RAIL_Y, easeOutCubic(pPeak / 0.12));
        px = s.trolleyRestCx;
      } else if (pPeak > 0.88) {
        py = lerp(RAIL_Y, 474, (pPeak - 0.88) / 0.12);
        px = CHUTE_X;
      }
      if (s.matchedTrolley) {
        const dx = px;
        setAttr(s.matchedTrolley, 'transform', `translate(${dx.toFixed(1)} 0)`);
      } else if (s.peakPacket) {
        setAttr(s.peakPacket, 'transform', `translate(${px.toFixed(1)} ${py.toFixed(1)})`);
        const pkOp = pPeak > 0.9 ? (1 - (pPeak - 0.9) / 0.1) * fadeMul : fadeMul;
        setAttr(s.peakPacket, 'opacity', pkOp.toFixed(2));
      }
    } else {
      if (s.matchedTrolley) {
        const dx = pPeak >= 1 ? CHUTE_X : s.trolleyRestCx;
        setAttr(s.matchedTrolley, 'transform', `translate(${dx.toFixed(1)} 0)`);
      } else if (s.peakPacket) {
        setAttr(s.peakPacket, 'opacity', 0);
      }
    }

    // Traveling area copy from St.4 along belt toward denominator (x=1550)
    if (pArea > 0 && pArea < 1) {
      const u = easeInOutQuad(pArea);
      const ax = lerp(ST4_CENTER_X, CHUTE_X, u);
      const size = lerp(ST4_SIZE * 0.75, 44, u);
      const ay = pArea > 0.75 ? lerp(BELT_Y - size, 554, (pArea - 0.75) / 0.25) : BELT_Y - size;
      setAttr(s.areaPacket, 'x', (ax - size / 2).toFixed(1));
      setAttr(s.areaPacket, 'y', ay.toFixed(1));
      setAttr(s.areaPacket, 'width', size.toFixed(1));
      setAttr(s.areaPacket, 'height', size.toFixed(1));
      const aOp = pArea > 0.88 ? (1 - (pArea - 0.88) / 0.12) * fadeMul : fadeMul;
      setAttr(s.areaPacket, 'opacity', aOp.toFixed(2));
    } else {
      setAttr(s.areaPacket, 'opacity', 0);
    }

    // Returning ratio packet ("16.0") sweeping left back to bezel beside B (x=178)
    if (pReturn > 0 && pReturn < 1) {
      const u = easeInOutQuad(pReturn);
      let rx = lerp(CHUTE_X, BEZEL_X, u);
      const returnRailY = RAIL_Y + 8;
      let ry = returnRailY;
      if (pReturn < 0.1) {
        rx = CHUTE_X;
        ry = lerp(500, returnRailY, easeOutCubic(pReturn / 0.1));
      } else if (pReturn > 0.84) {
        rx = BEZEL_X;
        ry = lerp(returnRailY, BEZEL_Y, easeInOutQuad((pReturn - 0.84) / 0.16));
      }
      setAttr(s.returnPacket, 'transform', `translate(${rx.toFixed(1)} ${ry.toFixed(1)})`);
      const rOp = pReturn > 0.92 ? (1 - (pReturn - 0.92) / 0.08) * fadeMul : fadeMul;
      setAttr(s.returnPacket, 'opacity', rOp.toFixed(2));
    } else {
      setAttr(s.returnPacket, 'opacity', 0);
    }

    // Subtle peak guide pulse when active
    if (s.peakGuide) {
      const active = pPeak > 0 && pPeak < 1;
      setAttr(s.peakGuide, 'stroke-width', active ? (3.6 + Math.sin(globalT * 8) * 0.6).toFixed(2) : 2.8);
      setAttr(s.peakGuide, 'opacity', active ? 1 : 0.85);
    }
  }

  function renderSideTransfer(s, pTransfer, fadeMul) {
    if (pTransfer > 0 && pTransfer < 1) {
      const u = easeInOutQuad(pTransfer);
      const x = lerp(1238, ST4_X0 - 6, u);
      const h = lerp(30, ST4_SIZE, u);
      const y = BELT_Y - h;
      setAttr(s.sideRibbon, 'x', x.toFixed(1));
      setAttr(s.sideRibbon, 'y', y.toFixed(1));
      setAttr(s.sideRibbon, 'width', 10);
      setAttr(s.sideRibbon, 'height', h.toFixed(1));
      setAttr(s.sideRibbon, 'opacity', fadeMul.toFixed(2));
    } else {
      setAttr(s.sideRibbon, 'opacity', 0);
    }
  }

  function updateBeltMotion(s, t) {
    const travel = t * BELT_SPEED;
    if (s.treadsStrip) {
      const shift = (travel % TREAD_SPACING) - TREAD_SPACING;
      setAttr(s.treadsStrip, 'transform', `translate(${shift.toFixed(1)} 0)`);
    }
    const angle = ((travel / ROLLER_R) * (180 / Math.PI)) % 360;
    const rotStr = `rotate(${angle.toFixed(1)})`;
    for (let i = 0; i < s.rollerInners.length; i++) {
      setAttr(s.rollerInners[i], 'transform', rotStr);
    }
  }

  function drawFrame(s, api, t) {
    updateBeltMotion(s, t);

    // Without Signals, keep conveyor moving calmly with no invented values
    if (!s.data.hasData) {
      hideAllTransit(s);
      updatePressHardware(s, Math.sin(t * 2) * 1.2, Math.sin(t * 2.5) * 2);
      updateMeanVisuals(s, false, 0, BELT_Y, 0, 0, BELT_Y + SCREED_PARK_DY, 1, '\u2013');
      updateSt4Square(s, 0, false);
      setText(s.ratioBezelVal, '\u2013');
      return;
    }

    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const localT = Math.max(0, t - stepStarted);
    const nStep = s.step || 1;

    if (nStep === 1) {
      // Step 1: 8.4 s cycle (feed 0..4.55 s, hold 3.85 s), only St.1, St.2, St.3 slots work
      const CYCLE = 8.4;
      const u = localT % CYCLE;
      const fadeMul = u > 8.0 ? clamp((CYCLE - u) / 0.4, 0, 1) : 1;

      hideAllTransit(s);
      renderFeedPhase(
        s,
        u,
        { beatDur: 0.45, slideDur: 0.22, tLeave: 0.14, tInPress: 0.52, pressDur: 0.4, tArriveSt3: 1.4 },
        t,
        fadeMul
      );
      updateMeanVisuals(s, false, 0, BELT_Y, 0, 0, BELT_Y + SCREED_PARK_DY, 1, '\u2013');
      updateSt4Square(s, 0, false);
      renderPeakAndReturn(s, 0, 0, 0, t, 1);
      setText(s.ratioBezelVal, '\u2013');
    } else if (nStep === 2) {
      // Step 2: 9.0 s cycle (starts seated -> join -> level 0.5 -> grow square 0.25 -> 3.9 s hold)
      const CYCLE = 9.0;
      const u = localT % CYCLE;
      const fadeMul = u > 8.6 ? clamp((CYCLE - u) / 0.4, 0, 1) : 1;

      hideAllTransit(s);
      showSeatedSt1(s, 0, u < 1.3, 1);
      updatePressHardware(s, Math.sin(t * 2.1) * 1.1, Math.sin(t * 2.6) * 2.2);

      const pJoin = clamp((u - 0.5) / 0.9, 0, 1);
      const pLevel = clamp((u - 1.4) / 1.4, 0, 1);
      const pTransfer = clamp((u - 2.8) / 0.9, 0, 1);
      const pSquare = clamp((u - 3.7) / 1.0, 0, 1);

      renderJoinAndLevel(s, pJoin, pLevel, t, fadeMul);
      renderSideTransfer(s, pTransfer, fadeMul);
      updateSt4Square(s, pSquare * fadeMul, u >= 3.7 && u <= 4.75);
      renderPeakAndReturn(s, 0, 0, 0, t, 1);
      setText(s.ratioBezelVal, '\u2013');
    } else if (nStep === 3) {
      // Step 3: 9.0 s cycle (starts from Step 2 state -> peak & area -> 16.0 returns -> stream restarts)
      const CYCLE = 9.0;
      const u = localT % CYCLE;

      hideAllTransit(s);
      // Continuous seamless period-8 stream restart inside St.1 while result holds
      const scrollU = clamp((u - 4.9) / 3.75, 0, 1);
      const scrollOffset = u >= 4.9 ? easeInOutQuad(scrollU) * s.data.n : 0;
      showSeatedSt1(s, scrollOffset, u >= 0.1 && u <= 2.2, 1);
      updatePressHardware(s, Math.sin(t * 2.1) * 1.1, Math.sin(t * 2.6) * 2.2);

      renderJoinAndLevel(s, 1, 1, t, 1);
      updateSt4Square(s, 1, false);

      const pPeak = clamp((u - 0.4) / 1.7, 0, 1);
      const pArea = clamp((u - 1.4) / 1.4, 0, 1);
      const pReturn = clamp((u - 3.3) / 1.6, 0, 1);
      const fadeReturn = u > 8.65 ? clamp((CYCLE - u) / 0.35, 0, 1) : 1;

      renderPeakAndReturn(s, pPeak, pArea, pReturn, t, fadeReturn);
      const bezelReady = u >= 4.9 && u <= 8.65;
      setText(s.ratioBezelVal, bezelReady ? s.data.ratioStr : '\u2013');
    } else {
      // Step 4 (Remember): Full 9.6 s cycle -> 2.8 s rock-steady finished hold (6.40..9.20 s)
      const CYCLE = 9.6;
      const u = localT % CYCLE;
      const fadeMul = u > 9.2 ? clamp((CYCLE - u) / 0.4, 0, 1) : 1;

      hideAllTransit(s);
      renderFeedPhase(
        s,
        u,
        { beatDur: 0.34, slideDur: 0.18, tLeave: 0.1, tInPress: 0.38, pressDur: 0.3, tArriveSt3: 1.08 },
        t,
        fadeMul
      );

      if (u >= 3.46) {
        const pJoin = clamp((u - 3.46) / 0.5, 0, 1);
        const pLevel = clamp((u - 3.96) / 0.7, 0, 1);
        renderJoinAndLevel(s, pJoin, pLevel, t, fadeMul);
      } else {
        updateMeanVisuals(s, false, 0, BELT_Y, 0, 0, BELT_Y + SCREED_PARK_DY, fadeMul, '\u2013');
      }

      const pTransfer = clamp((u - 4.66) / 0.3, 0, 1);
      const pSquare = clamp((u - 4.96) / 0.4, 0, 1);
      renderSideTransfer(s, pTransfer, fadeMul);
      updateSt4Square(s, u >= 4.96 ? pSquare * fadeMul : 0, u >= 4.96 && u <= 5.45);

      const pPeak = clamp((u - 4.7) / 0.9, 0, 1);
      const pArea = clamp((u - 5.36) / 0.44, 0, 1);
      const pReturn = clamp((u - 5.8) / 0.6, 0, 1);
      renderPeakAndReturn(s, pPeak, pArea, pReturn, t, fadeMul);

      const bezelReady = u >= 6.4 && u <= 9.2;
      setText(s.ratioBezelVal, bezelReady ? s.data.ratioStr : '\u2013');
    }
  }

  Scene.register(ID, {
    setup(api) {
      if (state) this.dispose();
      state = buildScene(api);
      if (state) {
        state.step = 1;
        drawFrame(state, api, 0);
      }
    },

    step(n, api) {
      if (!state) state = buildScene(api);
      if (!state) return;
      state.step = clamp(Number(n) || 1, 1, 4);
      const t = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      drawFrame(state, api, t);
    },

    draw(api, t) {
      if (!state) return;
      drawFrame(state, api, Number(t) || 0);
    },

    dispose() {
      if (!state) return;
      for (let i = 0; i < state.clearedGroups.length; i++) {
        const g = state.clearedGroups[i];
        while (g && g.firstChild) g.removeChild(g.firstChild);
      }
      if (state.st4Scaler && state.st4Scaler.parentNode) {
        const wrap = state.st4Scaler.parentNode;
        while (state.st4Scaler.firstChild) {
          wrap.appendChild(state.st4Scaler.firstChild);
        }
        wrap.removeChild(state.st4Scaler);
      }
      for (let i = 0; i < state.createdNodes.length; i++) {
        const node = state.createdNodes[i];
        if (node && node.parentNode) node.parentNode.removeChild(node);
      }
      for (let i = 0; i < state.restoredTransforms.length; i++) {
        const [node, tf] = state.restoredTransforms[i];
        if (node) node.setAttribute('transform', tf);
      }
      setText(state.ratioBezelVal, '\u2013');
      setText(state.meanVal, '\u2013');
      if (state.st4AreaText) setText(state.st4AreaText, '\u2013');
      setText(state.sideValue, '–');
      setText(state.fracNum, '–');
      setText(state.fracDen, '–');
      setText(state.fracRes, '–');
      setAttr(state.peakBadge, 'opacity', 0);
      state = null;
    },
  });
})();
