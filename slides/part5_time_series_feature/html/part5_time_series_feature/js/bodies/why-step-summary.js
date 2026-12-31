Scene.register('why-step-summary', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#why-step-summary-' + id);

    this.stepNum = 1;
    this.el = {
      foupCarrier: q('foup-carrier'),
      foupBox: q('foup-box'),
      opUpper: q('operator-upper'),
      opHead: q('operator-head'),
      opArm: q('operator-arm'),
      led1: q('led-1'),
      led2: q('led-2'),
      led3: q('led-3'),
      sprayGroup: q('spray-drops'),
      coilField: q('coil-field'),
      pumpRotor: q('pump-rotor'),
      pumpNeedle: q('pump-needle'),
      carrier: q('carrier'),
      wheelL: q('wheel-l'),
      wheelR: q('wheel-r'),
      traceCurve: q('trace-curve'),
      cursor: q('cursor'),
      cursorDot: q('cursor-dot'),
      phase1: q('phase-1'),
      phase2: q('phase-2'),
      phase3: q('phase-3'),
      phaseBar: q('phase-bar'),
      combinedHl: q('combined-hl'),
    };

    // Unscaled schematic trace function spanning x in [432, 1146]
    // Three distinct phase behaviours aligned to Stations 1, 2, 3
    this.traceY = (x) => {
      if (x <= 661) {
        const u = Math.max(0, (x - 432) / 229);
        return 822 - 46 * (1 - Math.exp(-3.2 * u)) + 5 * Math.sin(u * Math.PI * 5);
      }
      if (x <= 917) {
        const u = (x - 661) / 256;
        return 776 + 14 * Math.sin(u * Math.PI * 2) - 5.5 * Math.sin(u * Math.PI * 6);
      }
      const u = Math.min(1, (x - 917) / 229);
      return 776 + 46 * (1 - Math.exp(-3.5 * u)) + 3.5 * Math.sin(u * Math.PI * 3) * (1 - u);
    };

    // Build smooth schematic trace path matching traceY(x) exactly
    if (this.el.traceCurve) {
      let d = '';
      for (let x = 432; x <= 1146; x += 4) {
        const y = this.traceY(x);
        d += (x === 432 ? 'M' : 'L') + x + ' ' + y.toFixed(1) + ' ';
      }
      d += 'L1146 ' + this.traceY(1146).toFixed(1);
      this.el.traceCurve.setAttribute('d', d);
    }

    // Build spray droplets in Station 1 (7 nozzle streams, 2 drops each = 14 shapes)
    this.drops = [];
    if (this.el.sprayGroup) {
      while (this.el.sprayGroup.firstChild) {
        this.el.sprayGroup.removeChild(this.el.sprayGroup.firstChild);
      }
      const nozzles = [478, 496, 514, 533, 552, 570, 588];
      for (let i = 0; i < nozzles.length; i++) {
        for (let j = 0; j < 2; j++) {
          const line = document.createElementNS(svgNS, 'line');
          line.setAttribute('x1', String(nozzles[i]));
          line.setAttribute('x2', String(nozzles[i]));
          line.setAttribute('y1', '604');
          line.setAttribute('y2', '612');
          line.setAttribute('stroke', 'var(--sk-blue-line)');
          line.setAttribute('stroke-width', '2.5');
          line.setAttribute('stroke-linecap', 'round');
          this.el.sprayGroup.appendChild(line);
          this.drops.push({
            node: line,
            phase: (i * 0.17 + j * 0.5) % 1,
          });
        }
      }
    }
  },

  step(n, api) {
    this.stepNum = n;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el) return;

    const easeOut = (v) => {
      const c = Math.max(0, Math.min(1, v));
      return 1 - Math.pow(1 - c, 3);
    };

    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    // 1. Main movement: wafer carrier advancing left to right at constant speed
    const cycleDur = 10.5;
    const xStart = 350;
    const xEnd = 1230;
    const travelDist = xEnd - xStart;
    const u = ((t % cycleDur) + cycleDur) % cycleDur / cycleDur;
    const carrierX = xStart + u * travelDist;

    if (el.carrier) {
      el.carrier.setAttribute('transform', 'translate(' + carrierX.toFixed(2) + ' 688)');
    }
    const wheelDeg = ((carrierX - xStart) / 8) * (180 / Math.PI);
    if (el.wheelL) {
      el.wheelL.setAttribute('transform', 'translate(-32 10) rotate(' + wheelDeg.toFixed(1) + ')');
    }
    if (el.wheelR) {
      el.wheelR.setAttribute('transform', 'translate(32 10) rotate(' + wheelDeg.toFixed(1) + ')');
    }

    // 2. Consequence: unscaled trace cursor sweeps in lockstep with carrier
    const cursorX = Math.max(432, Math.min(1146, carrierX));
    const cursorY = this.traceY(cursorX);
    let cursorOpacity = 1;
    if (carrierX < 432) {
      cursorOpacity = Math.max(0, (carrierX - 398) / 34);
    } else if (carrierX > 1146) {
      cursorOpacity = Math.max(0, (1180 - carrierX) / 34);
    }
    if (el.cursor) {
      el.cursor.setAttribute('transform', 'translate(' + cursorX.toFixed(2) + ' 0)');
      el.cursor.setAttribute('opacity', cursorOpacity.toFixed(3));
    }
    if (el.cursorDot) {
      el.cursorDot.setAttribute('cy', cursorY.toFixed(2));
    }

    // 3. Station 1 spray droplets falling continuously
    for (let i = 0; i < this.drops.length; i++) {
      const d = this.drops[i];
      const p = (t * 1.15 + d.phase) % 1;
      const y1 = 602 + p * 66;
      const y2 = y1 + 8;
      const op = p < 0.12 ? p / 0.12 : (p > 0.85 ? (1 - p) / 0.15 : 0.85);
      d.node.setAttribute('y1', y1.toFixed(1));
      d.node.setAttribute('y2', y2.toFixed(1));
      d.node.setAttribute('opacity', op.toFixed(2));
    }

    // 4. Station 2 induction coil field gentle pulse
    if (el.coilField) {
      const coilOp = 0.35 + 0.55 * (0.5 + 0.5 * Math.sin(t * 5.2));
      el.coilField.setAttribute('opacity', coilOp.toFixed(2));
    }

    // 5. Station 3 vacuum pump rotor & pressure needle
    if (el.pumpRotor) {
      const rotorDeg = (t * 150) % 360;
      el.pumpRotor.setAttribute('transform', 'translate(1124 656) rotate(' + rotorDeg.toFixed(1) + ')');
    }
    if (el.pumpNeedle) {
      const ang = -0.8 + 0.16 * Math.sin(t * 3.1) + 0.08 * Math.sin(t * 7.4);
      const nx = 1124 + Math.cos(ang) * 7;
      const ny = 590 + Math.sin(ang) * 7;
      el.pumpNeedle.setAttribute('x2', nx.toFixed(1));
      el.pumpNeedle.setAttribute('y2', ny.toFixed(1));
    }

    // 6. Quiet movement: overhead FOUP wafer box slow rail drift & micro-sway
    const foupShift = Math.sin(t * 0.42) * 14;
    const foupTilt = Math.cos(t * 0.42) * 0.45;
    if (el.foupCarrier) {
      el.foupCarrier.setAttribute('transform', 'translate(' + foupShift.toFixed(2) + ' 0)');
    }
    if (el.foupBox) {
      el.foupBox.setAttribute('transform', 'rotate(' + foupTilt.toFixed(2) + ' 290 506)');
    }

    // 7. Quiet movement: clean-room operator breathing & console LEDs
    const breathY = Math.sin(t * 1.55) * 1.4;
    const headTilt = Math.sin(t * 0.65) * 2.2;
    const armShift = Math.sin(t * 0.9) * 1.8;
    if (el.opUpper) {
      el.opUpper.setAttribute('transform', 'translate(0 ' + breathY.toFixed(2) + ')');
    }
    if (el.opHead) {
      el.opHead.setAttribute('transform', 'rotate(' + headTilt.toFixed(2) + ' 185 606)');
    }
    if (el.opArm) {
      el.opArm.setAttribute('transform', 'translate(0 ' + armShift.toFixed(2) + ')');
    }
    if (el.led1) {
      el.led1.setAttribute('opacity', (0.55 + 0.45 * Math.sin(t * 2.1)).toFixed(2));
    }
    if (el.led2) {
      el.led2.setAttribute('opacity', (0.45 + 0.55 * Math.sin(t * 1.4 + 1.5)).toFixed(2));
    }
    if (el.led3) {
      el.led3.setAttribute('opacity', (0.6 + 0.4 * Math.sin(t * 2.8 + 3.0)).toFixed(2));
    }

    // 8. Step 2+: highlight 'Combined' block (completely hidden in Step 1)
    if (el.combinedHl) {
      let hlOp = 0;
      if (this.stepNum === 2) {
        hlOp = easeOut(stepElapsed / 0.45);
      } else if (this.stepNum >= 3) {
        hlOp = 1;
      }
      el.combinedHl.setAttribute('opacity', hlOp.toFixed(3));
    }

    // 9. Step 3: phase-span highlight follows cursor across the three station sections
    if (el.phase1 && el.phase2 && el.phase3 && el.phaseBar) {
      if (this.stepNum < 3) {
        el.phase1.setAttribute('opacity', '0');
        el.phase2.setAttribute('opacity', '0');
        el.phase3.setAttribute('opacity', '0');
        el.phaseBar.setAttribute('opacity', '0');
      } else {
        const pFade = easeOut(stepElapsed / 0.45) * cursorOpacity;
        const in1 = cursorX < 661;
        const in2 = cursorX >= 661 && cursorX < 917;
        const in3 = cursorX >= 917;
        el.phase1.setAttribute('opacity', (in1 ? pFade : 0).toFixed(3));
        el.phase2.setAttribute('opacity', (in2 ? pFade : 0).toFixed(3));
        el.phase3.setAttribute('opacity', (in3 ? pFade : 0).toFixed(3));
        if (in1) {
          el.phaseBar.setAttribute('x', '420');
          el.phaseBar.setAttribute('width', '241');
        } else if (in2) {
          el.phaseBar.setAttribute('x', '661');
          el.phaseBar.setAttribute('width', '256');
        } else {
          el.phaseBar.setAttribute('x', '917');
          el.phaseBar.setAttribute('width', '241');
        }
        el.phaseBar.setAttribute('opacity', pFade.toFixed(3));
      }
    }
  },

  dispose() {
    this.el = null;
    this.drops = null;
  },
});
