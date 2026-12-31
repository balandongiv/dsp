Scene.register('cell-lead', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#' + id);

    this.els = {
      cursor: q('cell-lead-cursor'),
      cursorW1: q('cell-lead-cursor-w1'),
      cursorW2: q('cell-lead-cursor-w2'),
      coolantFlow: q('cell-lead-coolant-flow'),
      hvCable: q('cell-lead-hv-cable'),
      bmsLed1: q('cell-lead-bms-led1'),
      bmsLed2: q('cell-lead-bms-led2'),
      cell25Pulse: q('cell-lead-cell25-pulse'),
      m1Ring: q('cell-lead-m1-ring'),
      m1Diamond: q('cell-lead-m1-diamond'),
      m2Ring: q('cell-lead-m2-ring'),
      m2Diamond: q('cell-lead-m2-diamond'),
      roadInterval: q('cell-lead-road-interval'),
      intervalDash: q('cell-lead-interval-dash'),
      roadContext: q('cell-lead-road-context'),
      postLine: q('cell-lead-post-line'),
    };

    this.currentStep = 1;
    this.trackStart = 148;
    this.trackEnd = 1776;
    this.trackLen = this.trackEnd - this.trackStart;
    this.speed = 180; // constant even display speed in px/s
    this.m1X = 832;
    this.m2X = 1520;
    this.wheelRadius = 6;
  },

  step(n, api) {
    this.currentStep = n;
  },

  draw(api, t, dt) {
    const els = this.els;
    if (!els || !els.cursor) return;

    const step = this.currentStep;
    const sinceStep = Math.max(0, t - (api.stepStarted || 0));

    // 1. Main movement: cursor sweeps left to right at an even display speed
    const dist = (t * this.speed) % this.trackLen;
    const cx = this.trackStart + dist;

    // Smooth opacity fade at track boundaries so loop has no harsh jump
    let cursorAlpha = 1;
    if (dist < 42) {
      cursorAlpha = dist / 42;
    } else if (dist > this.trackLen - 42) {
      cursorAlpha = (this.trackLen - dist) / 42;
    }

    els.cursor.setAttribute('transform', 'translate(' + cx.toFixed(2) + ' 692)');
    els.cursor.setAttribute('opacity', cursorAlpha.toFixed(3));

    // Cursor carriage rollers rotate proportionally to linear travel
    const wheelDeg = ((dist / this.wheelRadius) * (180 / Math.PI)) % 360;
    els.cursorW1.setAttribute('transform', 'translate(-13 15) rotate(' + wheelDeg.toFixed(1) + ')');
    els.cursorW2.setAttribute('transform', 'translate(13 15) rotate(' + wheelDeg.toFixed(1) + ')');

    // 2. Consequence movement: Milestone 1 (Cell 25) and Milestone 2 (Clear voltage drop) react as cursor passes
    const d1 = cx - this.m1X;
    if (d1 >= -18 && d1 <= 165) {
      const u1 = Math.max(0, Math.min(1, (d1 + 18) / 183));
      const ringR1 = 14 + u1 * 22;
      const ringOp1 = Math.sin(u1 * Math.PI) * 0.9;
      els.m1Ring.setAttribute('r', ringR1.toFixed(2));
      els.m1Ring.setAttribute('opacity', ringOp1.toFixed(3));

      const pulseOp = Math.sin(u1 * Math.PI) * 0.95;
      els.cell25Pulse.setAttribute('opacity', pulseOp.toFixed(3));

      const scale1 = 1 + Math.sin(u1 * Math.PI) * 0.14;
      els.m1Diamond.setAttribute(
        'transform',
        'translate(832 692) scale(' + scale1.toFixed(3) + ') translate(-832 -692)'
      );
    } else {
      els.m1Ring.setAttribute('opacity', '0');
      els.cell25Pulse.setAttribute('opacity', '0');
      els.m1Diamond.setAttribute('transform', '');
    }

    const d2 = cx - this.m2X;
    if (d2 >= -18 && d2 <= 165) {
      const u2 = Math.max(0, Math.min(1, (d2 + 18) / 183));
      const ringR2 = 14 + u2 * 22;
      const ringOp2 = Math.sin(u2 * Math.PI) * 0.9;
      els.m2Ring.setAttribute('r', ringR2.toFixed(2));
      els.m2Ring.setAttribute('opacity', ringOp2.toFixed(3));

      const scale2 = 1 + Math.sin(u2 * Math.PI) * 0.14;
      els.m2Diamond.setAttribute(
        'transform',
        'translate(1520 692) scale(' + scale2.toFixed(3) + ') translate(-1520 -692)'
      );
    } else {
      els.m2Ring.setAttribute('opacity', '0');
      els.m2Diamond.setAttribute('transform', '');
    }

    // Step-gated elements: strictly hidden before their step
    if (step >= 2) {
      const intervalOp = step === 2 ? Math.min(1, sinceStep / 0.55) : 1;
      els.roadInterval.setAttribute('opacity', intervalOp.toFixed(3));
      const dashOff = -((t * 28) % 20);
      els.intervalDash.setAttribute('stroke-dashoffset', dashOff.toFixed(2));
    } else {
      els.roadInterval.setAttribute('opacity', '0');
    }

    if (step >= 3) {
      const contextOp = Math.min(1, sinceStep / 0.55);
      els.roadContext.setAttribute('opacity', contextOp.toFixed(3));
      const postOff = -((t * 36) % 22);
      els.postLine.setAttribute('stroke-dashoffset', postOff.toFixed(2));
    } else {
      els.roadContext.setAttribute('opacity', '0');
    }

    // 3. Quiet ambient movements: laminar coolant flow, HV cable pulse, BMS status LEDs
    const coolantOff = -((t * 34) % 28);
    els.coolantFlow.setAttribute('stroke-dashoffset', coolantOff.toFixed(2));

    const hvOff = -((t * 18) % 12);
    els.hvCable.setAttribute('stroke-dashoffset', hvOff.toFixed(2));

    const ledPhase1 = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.1));
    const ledPhase2 = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.1 + 1.9));
    els.bmsLed1.setAttribute('opacity', ledPhase1.toFixed(3));
    els.bmsLed2.setAttribute('opacity', ledPhase2.toFixed(3));
  },

  dispose() {
    this.els = null;
  },
});
