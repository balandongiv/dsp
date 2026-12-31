Scene.register('raised-shelf', {
  setup(api) {
    const svg = api.slide;
    const NS = 'http://www.w3.org/2000/svg';
    const q = (id) => svg.querySelector('#raised-shelf-' + id);

    this.els = {
      shelf: q('shelf'),
      leftNut: q('left-nut'),
      rightNut: q('right-nut'),
      threadsL: q('threads-l'),
      threadsR: q('threads-r'),
      wheelRotor: q('wheel-rotor'),
      crankHandle: q('crank-handle'),
      chainLinks: q('chain-links'),
      shaftMarks: q('shaft-marks'),
      clutch: q('clutch'),
      bevelLT1: q('bevel-l-tooth1'),
      bevelLT2: q('bevel-l-tooth2'),
      crownLT1: q('crown-l-t1'),
      crownLT2: q('crown-l-t2'),
      crownLT3: q('crown-l-t3'),
      bevelRT1: q('bevel-r-tooth1'),
      bevelRT2: q('bevel-r-tooth2'),
      crownRT1: q('crown-r-t1'),
      crownRT2: q('crown-r-t2'),
      crownRT3: q('crown-r-t3'),
      levelRef: q('level-ref'),
      labelLevel: q('label-level'),
      labelTilt: q('label-tilt'),
      potterUpper: q('potter-upper'),
      potterHead: q('potter-head'),
      apronTie: q('apron-tie'),
      armUpperOut: q('arm-upper-out'),
      armUpperIn: q('arm-upper-in'),
      armForeOut: q('arm-fore-out'),
      armForeIn: q('arm-fore-in'),
      armHand: q('arm-hand'),
      motes: [q('mote-0'), q('mote-1'), q('mote-2'), q('mote-3')],
      brackets: [0, 1, 2, 3].map((i) => ({
        g: q('br-' + i),
        fill: q('br-fill-' + i),
        path: q('br-path-' + i),
      })),
    };

    // Build repeated fine details once in setup
    const makeEl = (tag, attrs) => {
      const el = document.createElementNS(NS, tag);
      for (const k in attrs) el.setAttribute(k, attrs[k]);
      return el;
    };

    // 1. Helical threads for left and right spindles (scroll by 12 px pitch)
    const buildThreads = (container, xLeft) => {
      if (!container || container.childNodes.length) return;
      for (let y = 512; y <= 786; y += 12) {
        container.appendChild(makeEl('line', {
          x1: xLeft, y1: y, x2: xLeft + 16, y2: y + 5,
          stroke: 'var(--sk-blue-line)', 'stroke-width': '2.2',
        }));
      }
    };
    buildThreads(this.els.threadsL, 752);
    buildThreads(this.els.threadsR, 1512);

    // 2. Floor ruler ticks (0 at floor y=816 up to y=516)
    const ticksG = q('ruler-ticks');
    if (ticksG && !ticksG.childNodes.length) {
      for (let y = 812; y >= 516; y -= 8) {
        const idx = Math.round((812 - y) / 8);
        const major = idx % 5 === 0;
        ticksG.appendChild(makeEl('line', {
          x1: 1636, y1: y, x2: major ? 1658 : 1647, y2: y,
          'stroke-width': major ? '2.8' : '1.6',
        }));
      }
    }

    // 3. Chain drive markers along vertical loop
    const chainG = this.els.chainLinks;
    if (chainG && !chainG.childNodes.length) {
      for (let y = 648; y <= 792; y += 12) {
        chainG.appendChild(makeEl('circle', {
          cx: 562, cy: y, r: '2.4', fill: 'var(--sk-card)',
        }));
        chainG.appendChild(makeEl('circle', {
          cx: 590, cy: y, r: '2.4', fill: 'var(--sk-card)',
        }));
      }
    }

    // 4. Horizontal drive shaft rotation marks
    const shaftG = this.els.shaftMarks;
    if (shaftG && !shaftG.childNodes.length) {
      this.shaftLines = [];
      const xs = [635, 675, 845, 925, 1005, 1085, 1215, 1295, 1375, 1455];
      for (let i = 0; i < xs.length; i++) {
        const l = makeEl('line', { x1: xs[i], y1: 778, x2: xs[i] + 18, y2: 778 });
        shaftG.appendChild(l);
        this.shaftLines.push({ el: l, x: xs[i] });
      }
    }

    // Geometry constants
    this.LIFT_MAX = 68;
    this.TILT_MAX = 72;
    this.PIVOT_X = 760;
    this.PIVOT_Y = 732;
    this.SPAN = 760; // 1520 - 760
    this.BASE_BOTTOM_Y = 744;
    this.VASE_XS = [855, 1045, 1235, 1425];

    // Crank & potter IK geometry
    this.CRANK_CX = 565;
    this.CRANK_CY = 658;
    this.CRANK_R = 40;
    this.L1 = 82;
    this.L2 = 82;

    // Step state
    this.currentStep = 1;
    this.prevState = { lift: 0, tilt: 0, clutch: 0 };
    this.entryState = null;
    this.lastComputed = { lift: 0, tilt: 0, clutch: 0 };
  },

  step(n, api) {
    const prev = this.currentStep;
    this.currentStep = n;
    // Capture smooth transition entry state if advancing live
    if (n === 2 && prev === 1 && api && api.stepStarted > 0.05) {
      this.entryState = { ...this.lastComputed };
    } else {
      this.entryState = null;
    }
  },

  draw(api, t, dt) {
    const els = this.els;
    if (!els) return;

    const u = Math.max(0, t - (api.stepStarted || 0));
    const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
    const smooth = (v) => {
      const c = clamp01(v);
      return c * c * (3 - 2 * c);
    };

    let lift = 0;
    let tilt = 0;
    let clutch = 0; // 0 = engaged (both spindles), 1 = disengaged (right spindle only)
    let levelLabelOp = 0;
    let tiltLabelOp = 0;
    let levelRefOp = 0;

    if (this.currentStep <= 1) {
      // Step 1: Level lift -> pause -> disengage clutch & tilt -> hold -> smooth reset
      const T1 = 11.4;
      const cyc = u % T1;

      if (cyc < 2.8) {
        // Level lift up
        const p = smooth(cyc / 2.8);
        lift = this.LIFT_MAX * p;
        tilt = 0;
        clutch = 0;
        levelLabelOp = smooth((cyc - 0.5) / 0.6);
      } else if (cyc < 4.2) {
        // Pause at level lift, clutch disengages near end
        lift = this.LIFT_MAX;
        tilt = 0;
        clutch = smooth((cyc - 3.5) / 0.5);
        levelLabelOp = 1 - smooth((cyc - 3.7) / 0.5);
      } else if (cyc < 7.2) {
        // Right spindle only: shelf tilts
        const p = smooth((cyc - 4.2) / 3.0);
        lift = this.LIFT_MAX;
        tilt = this.TILT_MAX * p;
        clutch = 1;
        tiltLabelOp = smooth((cyc - 4.6) / 0.6);
        levelRefOp = smooth((cyc - 4.3) / 0.5) * 0.85;
      } else if (cyc < 9.0) {
        // Hold tilted for reading
        lift = this.LIFT_MAX;
        tilt = this.TILT_MAX;
        clutch = 1;
        tiltLabelOp = 1 - smooth((cyc - 8.5) / 0.5);
        levelRefOp = 0.85 * (1 - smooth((cyc - 8.6) / 0.4));
      } else if (cyc < 10.1) {
        // Smooth unwind tilt
        const p = 1 - smooth((cyc - 9.0) / 1.1);
        lift = this.LIFT_MAX;
        tilt = this.TILT_MAX * p;
        clutch = 1 - smooth((cyc - 9.8) / 0.3);
      } else {
        // Smooth lower back to baseline for next cycle
        const p = 1 - smooth((cyc - 10.1) / 1.1);
        lift = this.LIFT_MAX * p;
        tilt = 0;
        clutch = 0;
      }
    } else {
      // Step 2: Return level -> lower all together -> gentle repeating level lift & lower
      const startLift = this.entryState ? this.entryState.lift : this.LIFT_MAX;
      const startTilt = this.entryState ? this.entryState.tilt : this.TILT_MAX;

      if (u < 2.2) {
        // Return to level from tilted state
        const p = smooth(u / 2.2);
        lift = startLift + (this.LIFT_MAX - startLift) * p;
        tilt = startTilt * (1 - p);
        clutch = 1 - smooth((u - 1.8) / 0.4);
        levelRefOp = (1 - p) * 0.65;
        tiltLabelOp = (1 - smooth(u / 0.6)) * (startTilt > 10 ? 1 : 0);
      } else if (u < 3.0) {
        // Brief pause at level, clutch re-engaged
        lift = this.LIFT_MAX;
        tilt = 0;
        clutch = 0;
        levelLabelOp = smooth((u - 2.2) / 0.4);
      } else if (u < 5.8) {
        // Lower together uniformly (reversing constant offset)
        const p = 1 - smooth((u - 3.0) / 2.8);
        lift = this.LIFT_MAX * p;
        tilt = 0;
        clutch = 0;
        levelLabelOp = 1 - smooth((u - 5.1) / 0.6);
      } else {
        // Continuous calm loop showing reversible uniform offset
        const cyc = (u - 5.8) % 8.4;
        if (cyc < 1.4) {
          lift = 0;
          levelLabelOp = 0;
        } else if (cyc < 4.0) {
          const p = smooth((cyc - 1.4) / 2.6);
          lift = this.LIFT_MAX * p;
          levelLabelOp = smooth((cyc - 2.0) / 0.6);
        } else if (cyc < 5.4) {
          lift = this.LIFT_MAX;
          levelLabelOp = 1;
        } else if (cyc < 8.0) {
          const p = 1 - smooth((cyc - 5.4) / 2.6);
          lift = this.LIFT_MAX * p;
          levelLabelOp = 1 - smooth((cyc - 7.3) / 0.6);
        } else {
          lift = 0;
          levelLabelOp = 0;
        }
        tilt = 0;
        clutch = 0;
      }
    }

    this.lastComputed = { lift, tilt, clutch };

    // 1. Shelf & nut blocks
    const angleRad = Math.atan2(tilt, this.SPAN);
    const angleDeg = (angleRad * 180) / Math.PI;
    els.shelf.setAttribute(
      'transform',
      `translate(0 ${(-lift).toFixed(2)}) rotate(${(-angleDeg).toFixed(3)} ${this.PIVOT_X} ${this.PIVOT_Y})`
    );
    els.leftNut.setAttribute('transform', `translate(0 ${(-lift).toFixed(2)})`);
    els.rightNut.setAttribute('transform', `translate(0 ${(-(lift + tilt)).toFixed(2)})`);

    // 2. Threaded spindles scroll (pitch = 12 px)
    const threadOffsetL = ((lift * 1.4) % 12 + 12) % 12;
    const threadOffsetR = (((lift + tilt) * 1.4) % 12 + 12) % 12;
    els.threadsL.setAttribute('transform', `translate(0 ${(-threadOffsetL).toFixed(2)})`);
    els.threadsR.setAttribute('transform', `translate(0 ${(-threadOffsetR).toFixed(2)})`);

    // 3. Crank wheel, chain drive, shaft & bevel gears
    const crankRad = (lift + tilt) * 0.16;
    const crankDeg = (crankRad * 180) / Math.PI;
    els.wheelRotor.setAttribute(
      'transform',
      `rotate(${crankDeg.toFixed(2)} ${this.CRANK_CX} ${this.CRANK_CY})`
    );

    const handleX = this.CRANK_CX + this.CRANK_R * Math.cos(crankRad);
    const handleY = this.CRANK_CY + this.CRANK_R * Math.sin(crankRad);
    els.crankHandle.setAttribute(
      'transform',
      `translate(${(handleX - 605).toFixed(2)} ${(handleY - 658).toFixed(2)})`
    );

    const chainShift = ((lift + tilt) * 1.35) % 12;
    els.chainLinks.setAttribute('transform', `translate(0 ${chainShift.toFixed(2)})`);

    // Drive shaft rotating stripe illusion
    const shaftPhase = (crankRad * 2) % (Math.PI * 2);
    const shaftY = 782 + Math.sin(shaftPhase) * 3.5;
    if (this.shaftLines) {
      for (let i = 0; i < this.shaftLines.length; i++) {
        const yStr = shaftY.toFixed(2);
        this.shaftLines[i].el.setAttribute('y1', yStr);
        this.shaftLines[i].el.setAttribute('y2', yStr);
      }
    }

    // Clutch collar slides left when disengaged
    els.clutch.setAttribute('transform', `translate(${(-clutch * 14).toFixed(2)} 0)`);

    // Bevel gear teeth motion
    const phaseL = (lift * 0.45) % 1;
    const phaseR = ((lift + tilt) * 0.45) % 1;
    els.bevelLT1.setAttribute('y1', (772 + phaseL * 10).toFixed(1));
    els.bevelLT1.setAttribute('y2', (772 + phaseL * 10).toFixed(1));
    els.bevelLT2.setAttribute('y1', (782 + phaseL * 10).toFixed(1));
    els.bevelLT2.setAttribute('y2', (782 + phaseL * 10).toFixed(1));
    els.crownLT1.setAttribute('x1', (748 + phaseL * 8).toFixed(1));
    els.crownLT1.setAttribute('x2', (748 + phaseL * 8).toFixed(1));
    els.crownLT2.setAttribute('x1', (756 + phaseL * 8).toFixed(1));
    els.crownLT2.setAttribute('x2', (756 + phaseL * 8).toFixed(1));
    els.crownLT3.setAttribute('x1', (764 + phaseL * 8).toFixed(1));
    els.crownLT3.setAttribute('x2', (764 + phaseL * 8).toFixed(1));

    els.bevelRT1.setAttribute('y1', (772 + phaseR * 10).toFixed(1));
    els.bevelRT1.setAttribute('y2', (772 + phaseR * 10).toFixed(1));
    els.bevelRT2.setAttribute('y1', (782 + phaseR * 10).toFixed(1));
    els.bevelRT2.setAttribute('y2', (782 + phaseR * 10).toFixed(1));
    els.crownRT1.setAttribute('x1', (1508 + phaseR * 8).toFixed(1));
    els.crownRT1.setAttribute('x2', (1508 + phaseR * 8).toFixed(1));
    els.crownRT2.setAttribute('x1', (1516 + phaseR * 8).toFixed(1));
    els.crownRT2.setAttribute('x2', (1516 + phaseR * 8).toFixed(1));
    els.crownRT3.setAttribute('x1', (1524 + phaseR * 8).toFixed(1));
    els.crownRT3.setAttribute('x2', (1524 + phaseR * 8).toFixed(1));

    // 4. Orange height-shift brackets under the 4 vases
    const tanA = Math.tan(angleRad);
    for (let i = 0; i < 4; i++) {
      const vx = this.VASE_XS[i];
      const br = els.brackets[i];
      const h = lift + (vx - this.PIVOT_X) * tanA;
      if (h < 3) {
        br.g.setAttribute('opacity', '0');
      } else {
        const yTop = this.BASE_BOTTOM_Y - h;
        const yBot = this.BASE_BOTTOM_Y;
        const op = clamp01((h - 3) / 14);
        br.g.setAttribute('opacity', op.toFixed(3));
        br.fill.setAttribute('y', yTop.toFixed(2));
        br.fill.setAttribute('height', h.toFixed(2));
        const d =
          `M${vx - 14} ${yTop.toFixed(1)} H${vx + 14} ` +
          `M${vx} ${yTop.toFixed(1)} V${yBot.toFixed(1)} ` +
          `M${vx - 14} ${yBot.toFixed(1)} H${vx + 14}`;
        br.path.setAttribute('d', d);
      }
    }

    // 5. Reference line & labels
    els.levelRef.setAttribute('opacity', levelRefOp.toFixed(3));
    els.labelLevel.setAttribute('opacity', levelLabelOp.toFixed(3));
    els.labelTilt.setAttribute('opacity', tiltLabelOp.toFixed(3));

    // 6. Potter breathing, apron sway & 2-bone IK front arm
    const breath = Math.sin(t * 1.9);
    const bodyLeanX = (handleX - this.CRANK_CX) * 0.09;
    const bodyBobY = breath * 1.8 + (handleY - this.CRANK_CY) * 0.04;
    els.potterUpper.setAttribute(
      'transform',
      `translate(${bodyLeanX.toFixed(2)} ${bodyBobY.toFixed(2)})`
    );
    const headNod = Math.sin(t * 1.3 + 0.6) * 2.2 - (tilt / this.TILT_MAX) * 3.5;
    els.potterHead.setAttribute('transform', `rotate(${headNod.toFixed(2)} 455 568)`);

    const sway = Math.sin(t * 2.4 + 0.4) * 5 + bodyLeanX * 0.6;
    els.apronTie.setAttribute(
      'd',
      `M422 674 C${(406 + sway * 0.4).toFixed(1)} 686 ${(402 + sway * 0.8).toFixed(1)} 706 ${(406 + sway).toFixed(1)} 724`
    );

    // 2-bone IK from shoulder to orbiting crank handle (elbow bends downward)
    const sx = 452 + bodyLeanX;
    const sy = 598 + bodyBobY;
    const dx = handleX - sx;
    const dy = handleY - sy;
    const dist = Math.min(Math.hypot(dx, dy), this.L1 + this.L2 - 1);
    const baseA = Math.atan2(dy, dx);
    const cosA = clamp01(
      ((this.L1 * this.L1 + dist * dist - this.L2 * this.L2) / (2 * this.L1 * dist) + 1) / 2
    ) * 2 - 1;
    const elbowA = baseA + Math.acos(cosA); // + bends elbow naturally downward
    const ex = sx + this.L1 * Math.cos(elbowA);
    const ey = sy + this.L1 * Math.sin(elbowA);

    els.armUpperOut.setAttribute('x1', sx.toFixed(1));
    els.armUpperOut.setAttribute('y1', sy.toFixed(1));
    els.armUpperOut.setAttribute('x2', ex.toFixed(1));
    els.armUpperOut.setAttribute('y2', ey.toFixed(1));
    els.armUpperIn.setAttribute('x1', sx.toFixed(1));
    els.armUpperIn.setAttribute('y1', sy.toFixed(1));
    els.armUpperIn.setAttribute('x2', ex.toFixed(1));
    els.armUpperIn.setAttribute('y2', ey.toFixed(1));

    els.armForeOut.setAttribute('x1', ex.toFixed(1));
    els.armForeOut.setAttribute('y1', ey.toFixed(1));
    els.armForeOut.setAttribute('x2', handleX.toFixed(1));
    els.armForeOut.setAttribute('y2', handleY.toFixed(1));
    els.armForeIn.setAttribute('x1', ex.toFixed(1));
    els.armForeIn.setAttribute('y1', ey.toFixed(1));
    els.armForeIn.setAttribute('x2', handleX.toFixed(1));
    els.armForeIn.setAttribute('y2', handleY.toFixed(1));

    els.armHand.setAttribute('cx', handleX.toFixed(1));
    els.armHand.setAttribute('cy', handleY.toFixed(1));

    // 7. Quiet ambient workshop dust motes
    for (let i = 0; i < els.motes.length; i++) {
      const m = els.motes[i];
      if (!m) continue;
      const mx = Math.sin(t * (0.45 + i * 0.13) + i * 1.7) * 14;
      const my = Math.cos(t * (0.35 + i * 0.11) + i * 2.1) * 9;
      m.setAttribute('transform', `translate(${mx.toFixed(1)} ${my.toFixed(1)})`);
    }
  },

  dispose() {
    this.els = null;
    this.shaftLines = null;
  },
});
