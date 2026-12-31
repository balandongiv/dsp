Scene.register('train-frame', {
  _refs: null,
  _step: 1,
  _POST_SPACING: 270,
  _PANE_WIDTH: 1080,
  _WIN_X1: 656,
  _CRUISE_SPEED: 108,
  _CRUISE_RAMP: 1.2,
  _DWELL_DUR: 5.2,
  _ROLL_ACC: 1.0,
  _ROLL_CRUISE_DUR: 5.0,
  _ROLL_DEC: 1.0,
  _ROLL_V: 180,

  _buildEl(tag, attrs) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs) {
      el.setAttribute(k, String(attrs[k]));
    }
    return el;
  },

  setup(api) {
    const slide = api.slide;
    const postsGroup = slide.querySelector('#train-frame-posts');
    const sleepersGroup = slide.querySelector('#train-frame-sleepers');
    const pebblesGroup = slide.querySelector('#train-frame-pebbles');

    if (postsGroup) postsGroup.replaceChildren();
    if (sleepersGroup) sleepersGroup.replaceChildren();
    if (pebblesGroup) pebblesGroup.replaceChildren();

    const posts = [];
    if (postsGroup) {
      for (let i = 0; i < 6; i++) {
        const use = this._buildEl('use', { href: '#train-frame-post-def' });
        postsGroup.appendChild(use);
        posts.push(use);
      }
    }

    if (sleepersGroup) {
      for (let i = 0; i < 14; i++) {
        const sx = 640 + i * 90;
        const r = this._buildEl('rect', {
          x: sx,
          y: 697,
          width: 24,
          height: 8,
          rx: 2,
          fill: 'var(--sk-pale-border)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 1.5,
        });
        sleepersGroup.appendChild(r);
      }
    }

    if (pebblesGroup) {
      for (let i = 0; i < 5; i++) {
        const u = this._buildEl('use', {
          href: '#train-frame-pebbles-tile',
          x: 640 + i * 270,
          y: 0,
        });
        pebblesGroup.appendChild(u);
      }
    }

    this._refs = {
      posts,
      sleepersGroup,
      pebblesGroup,
      clouds: slide.querySelector('#train-frame-clouds'),
      farhills: slide.querySelector('#train-frame-farhills'),
      midhills: slide.querySelector('#train-frame-midhills'),
      extBob: slide.querySelector('#train-frame-exterior-bob'),
      hemL: slide.querySelector('#train-frame-curtain-left-hem'),
      hemR: slide.querySelector('#train-frame-curtain-right-hem'),
      tasselL: slide.querySelector('#train-frame-tassel-left'),
      tasselR: slide.querySelector('#train-frame-tassel-right'),
      strap: slide.querySelector('#train-frame-strap'),
      passenger: slide.querySelector('#train-frame-passenger'),
      head: slide.querySelector('#train-frame-head'),
      arm: slide.querySelector('#train-frame-arm'),
    };
    this._step = 1;
  },

  step(n) {
    this._step = n >= 2 ? 2 : 1;
  },

  _mod(val, period) {
    return ((val % period) + period) % period;
  },

  _cruiseState(t) {
    const tc = Math.max(0, t);
    const R = this._CRUISE_RAMP;
    const V = this._CRUISE_SPEED;
    if (tc < R) {
      const u = tc / R;
      const u2 = u * u;
      const u3 = u2 * u;
      return {
        pos: V * R * (u3 - 0.5 * u3 * u),
        vel: V * (3 * u2 - 2 * u3),
        acc: (V / R) * (6 * u - 6 * u2),
        mode: 'roll',
        dwellTau: 0,
      };
    }
    return {
      pos: 0.5 * V * R + V * (tc - R),
      vel: V,
      acc: 0,
      mode: 'roll',
      dwellTau: 0,
    };
  },

  _trapezoidRoll(tau) {
    const A = this._ROLL_ACC;
    const C = this._ROLL_CRUISE_DUR;
    const D = this._ROLL_DEC;
    const V = this._ROLL_V;
    if (tau <= 0) return { dp: 0, vel: 0, acc: 0 };
    if (tau < A) {
      const acc = V / A;
      return { dp: 0.5 * acc * tau * tau, vel: acc * tau, acc };
    }
    if (tau < A + C) {
      return { dp: 0.5 * V * A + V * (tau - A), vel: V, acc: 0 };
    }
    if (tau < A + C + D) {
      const td = tau - (A + C);
      const acc = -V / D;
      return {
        dp: 0.5 * V * A + V * C + V * td + 0.5 * acc * td * td,
        vel: V + acc * td,
        acc,
      };
    }
    return { dp: this._PANE_WIDTH, vel: 0, acc: 0 };
  },

  _hermiteRoll(tau, T, dist, v0) {
    const u = Math.max(0, Math.min(1, tau / T));
    const u2 = u * u;
    const u3 = u2 * u;
    const m0 = v0 * T;
    return {
      dp: (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * dist,
      vel: ((3 * u2 - 4 * u + 1) * m0 + (-6 * u2 + 6 * u) * dist) / T,
      acc: ((6 * u - 4) * m0 + (-12 * u + 6) * dist) / (T * T),
    };
  },

  _step2State(t, tStart) {
    const tau = Math.max(0, t - tStart);
    const rollDur = this._ROLL_ACC + this._ROLL_CRUISE_DUR + this._ROLL_DEC;
    const cycleDur = this._DWELL_DUR + rollDur;
    const startSt = this._cruiseState(tStart);
    const p0 = startSt.pos;

    let firstHold = 0;
    let firstStopPos = 0;
    let firstRollDur = rollDur;
    let useTrapezoidFirst = false;

    if (tStart <= 0.001) {
      firstHold = 1.0;
      firstStopPos = this._PANE_WIDTH;
      useTrapezoidFirst = true;
    } else {
      const rem = this._mod(Math.ceil(p0 / this._POST_SPACING) * this._POST_SPACING - p0, this._POST_SPACING);
      const dist = this._PANE_WIDTH + rem;
      firstStopPos = p0 + dist;
      firstRollDur = Math.max(6.2, dist / 150);
    }

    if (tau < firstHold) {
      return { pos: p0, vel: 0, acc: 0, mode: 'dwell', dwellTau: tau + 1.0 };
    }
    if (tau < firstHold + firstRollDur) {
      const rt = tau - firstHold;
      const m = useTrapezoidFirst
        ? this._trapezoidRoll(rt)
        : this._hermiteRoll(rt, firstRollDur, firstStopPos - p0, startSt.vel);
      return { pos: p0 + m.dp, vel: m.vel, acc: m.acc, mode: 'roll', dwellTau: 0 };
    }

    const afterFirst = tau - (firstHold + firstRollDur);
    const cycleIdx = Math.floor(afterFirst / cycleDur);
    const cTau = afterFirst - cycleIdx * cycleDur;
    const basePos = firstStopPos + cycleIdx * this._PANE_WIDTH;

    if (cTau < this._DWELL_DUR) {
      return { pos: basePos, vel: 0, acc: 0, mode: 'dwell', dwellTau: cTau };
    }
    const m = this._trapezoidRoll(cTau - this._DWELL_DUR);
    return { pos: basePos + m.dp, vel: m.vel, acc: m.acc, mode: 'roll', dwellTau: 0 };
  },

  draw(api, t) {
    const r = this._refs;
    if (!r) return;

    const tStart = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const st = this._step >= 2 ? this._step2State(t, tStart) : this._cruiseState(t);
    const pos = st.pos;
    const velRatio = Math.min(1.2, Math.abs(st.vel) / this._ROLL_V);

    // 1. Hero amber posts (6 seamless instances spaced by 270 px)
    const S = this._POST_SPACING;
    const shift = this._mod(pos, S);
    for (let i = 0; i < r.posts.length; i++) {
      const px = this._WIN_X1 + 135 + (i - 1) * S - shift;
      r.posts[i].setAttribute('transform', 'translate(' + px.toFixed(1) + ' 0)');
    }

    // 2. Parallax exterior layers locked to carriage motion
    if (r.sleepersGroup) {
      r.sleepersGroup.setAttribute('transform', 'translate(' + (-this._mod(pos, 90)).toFixed(1) + ' 0)');
    }
    if (r.pebblesGroup) {
      r.pebblesGroup.setAttribute('transform', 'translate(' + (-this._mod(pos, S)).toFixed(1) + ' 0)');
    }
    if (r.midhills) {
      r.midhills.setAttribute('transform', 'translate(' + (-this._mod(pos * 0.44, this._PANE_WIDTH)).toFixed(1) + ' 0)');
    }
    if (r.farhills) {
      r.farhills.setAttribute('transform', 'translate(' + (-this._mod(pos * 0.2, this._PANE_WIDTH)).toFixed(1) + ' 0)');
    }
    if (r.clouds) {
      r.clouds.setAttribute('transform', 'translate(' + (-this._mod(pos * 0.08 + t * 12, this._PANE_WIDTH)).toFixed(1) + ' 0)');
    }

    // 3. Subtle carriage suspension rail-joint bob applied to exterior view
    if (r.extBob) {
      const bob = velRatio * (Math.sin(t * 11.4) * 1.1 + Math.sin(t * 2.8) * 0.8);
      r.extBob.setAttribute('transform', 'translate(0 ' + bob.toFixed(2) + ')');
    }

    // 4. Inertial sway of right-wall grab strap (lags backward during +a, forward during braking)
    const accelTilt = Math.max(-18, Math.min(18, st.acc * 0.08));
    if (r.strap) {
      const strapSway = accelTilt + Math.sin(t * 2.15 + 0.4) * (1.8 + velRatio * 2.6) + Math.sin(t * 3.7) * 0.9 * velRatio;
      r.strap.setAttribute('transform', 'translate(1866 306) rotate(' + strapSway.toFixed(2) + ')');
    }

    // 5. Curtains & tassels gentle independent rhythms
    const breeze = Math.sin(t * 1.55) * (0.9 + velRatio * 1.1);
    const breezeR = Math.sin(t * 1.38 + 1.2) * (0.85 + velRatio * 1.0);
    if (r.hemL) {
      const skewL = breeze + accelTilt * 0.08;
      r.hemL.setAttribute('transform', 'translate(577 516) skewX(' + skewL.toFixed(2) + ') translate(-577 -516)');
    }
    if (r.hemR) {
      const skewR = breezeR + accelTilt * 0.08;
      r.hemR.setAttribute('transform', 'translate(1811 516) skewX(' + skewR.toFixed(2) + ') translate(-1811 -516)');
    }
    if (r.tasselL) {
      const tasL = accelTilt * 0.45 + Math.sin(t * 2.6 + 0.7) * (2.6 + velRatio * 2.4);
      r.tasselL.setAttribute('transform', 'translate(611 522) rotate(' + tasL.toFixed(2) + ')');
    }
    if (r.tasselR) {
      const tasR = accelTilt * 0.45 + Math.sin(t * 2.4 + 2.1) * (2.4 + velRatio * 2.2);
      r.tasselR.setAttribute('transform', 'translate(1777 522) rotate(' + tasR.toFixed(2) + ')');
    }

    // 6. Passenger breathing, attentive head nod & finger counting across visible posts
    const breath = Math.sin(t * 1.75) * 1.6;
    if (r.passenger) {
      r.passenger.setAttribute('transform', 'translate(0 ' + breath.toFixed(2) + ')');
    }

    let headDeg = Math.sin(t * 0.9) * 1.2;
    let armDeg = 0;
    let armShiftX = 0;

    if (st.mode === 'dwell') {
      // Smoothly point left-to-right across the 4 fresh centered posts (0 -> 1 -> 2 -> 3)
      const dt = st.dwellTau;
      const idxF = Math.max(0, Math.min(3, (dt - 0.35) / 1.05));
      const idx = Math.floor(idxF);
      const frac = idxF - idx;
      const tap = Math.sin(Math.min(1, frac / 0.55) * Math.PI) * (dt >= 0.35 && dt <= 4.75 ? 1 : 0);
      const smoothPos = idx + Math.max(0, Math.min(1, (frac - 0.55) / 0.45));
      armDeg = -5.5 + smoothPos * 3.4 - tap * 2.4;
      armShiftX = tap * 8 + smoothPos * 2;
      headDeg = -2.2 + smoothPos * 1.8;
    } else {
      // Track each entering/passing post rhythmically with a calm finger beat
      const postPhase = this._mod(pos, S) / S;
      const beat = Math.exp(-Math.pow((postPhase - 0.5) / 0.17, 2));
      armDeg = -3.8 - beat * 3.2 + Math.sin(t * 2.1) * 0.8;
      armShiftX = beat * 9;
      headDeg = Math.sin(postPhase * Math.PI * 2) * 1.6 + 0.8;
    }

    if (r.head) {
      r.head.setAttribute('transform', 'translate(594 756) rotate(' + headDeg.toFixed(2) + ')');
    }
    if (r.arm) {
      r.arm.setAttribute(
        'transform',
        'translate(' + (638 + armShiftX).toFixed(1) + ' 796) rotate(' + armDeg.toFixed(2) + ')'
      );
    }
  },

  dispose() {
    this._refs = null;
  },
});
