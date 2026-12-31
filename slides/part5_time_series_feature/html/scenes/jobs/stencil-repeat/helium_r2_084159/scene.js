Scene.register('stencil-repeat', {
  _els: null,
  _step: 0,
  _lastStep: 0,
  _hasDrawn: false,
  _currentK: 0,
  _startK: 0,
  _created: null,

  setup(api) {
    const slide = api.slide;
    const SVG_NS = '[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)';
    this._created = [];

    const make = (tag, attrs) => {
      const el = document.createElementNS(SVG_NS, tag);
      for (const key in attrs) {
        el.setAttribute(key, String(attrs[key]));
      }
      return el;
    };

    const q = (sel) => slide.querySelector(sel);
    this._els = {
      stencil: q('#stencil-repeat-stencil'),
      amber: q('#stencil-repeat-stencil-motifs-amber'),
      gaugeFill: q('#stencil-repeat-gauge-fill'),
      gaugePointer: q('#stencil-repeat-gauge-pointer'),
      pointerDot: q('#stencil-repeat-pointer-dot'),
      pip0: q('#stencil-repeat-pip-0'),
      pip2: q('#stencil-repeat-pip-2'),
      pip4: q('#stencil-repeat-pip-4'),
      forearm: q('#stencil-repeat-forearm'),
      hand: q('#stencil-repeat-hand'),
      ink1: q('#stencil-repeat-ink-1'),
      ink2: q('#stencil-repeat-ink-2'),
      paddle: q('#stencil-repeat-stir-paddle'),
      wheels: [
        q('#stencil-repeat-wheel-0'),
        q('#stencil-repeat-wheel-1'),
        q('#stencil-repeat-wheel-2'),
        q('#stencil-repeat-wheel-3'),
      ],
      prints: [
        q('#stencil-repeat-print-0'),
        q('#stencil-repeat-print-1'),
        q('#stencil-repeat-print-2'),
        q('#stencil-repeat-print-3'),
      ],
      subticks: q('#stencil-repeat-gauge-subticks'),
      sprockets: q('#stencil-repeat-sprockets'),
    };

    if (this._els.subticks && !this._els.subticks.hasChildNodes()) {
      for (let seg = 0; seg < 4; seg += 1) {
        const baseX = 724 + seg * 108;
        for (let s = 1; s <= 3; s += 1) {
          const sx = baseX + s * 27;
          const tick = make('line', {
            x1: sx,
            y1: s === 2 ? 757 : 761,
            x2: sx,
            y2: 766,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': s === 2 ? '2.2' : '1.8',
            'stroke-linecap': 'round',
          });
          this._els.subticks.appendChild(tick);
          this._created.push(tick);
        }
      }
    }

    if (this._els.sprockets && !this._els.sprockets.hasChildNodes()) {
      for (let i = 0; i < 15; i += 1) {
        const px = 380 + i * 49;
        const topHole = make('rect', {
          x: px,
          y: 547,
          width: 9,
          height: 5,
          rx: 1.5,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-pale-border)',
          'stroke-width': '1.2',
        });
        const botHole = make('rect', {
          x: px,
          y: 660,
          width: 9,
          height: 5,
          rx: 1.5,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-pale-border)',
          'stroke-width': '1.2',
        });
        this._els.sprockets.appendChild(topHole);
        this._els.sprockets.appendChild(botHole);
        this._created.push(topHole, botHole);
      }
    }

    this._step = 0;
    this._lastStep = 0;
    this._hasDrawn = false;
    this._currentK = 0;
    this._startK = 0;
  },

  step(n, api) {
    const nextStep = Math.max(0, Math.min(2, Number(n) || 0));
    if (!this._hasDrawn) {
      this._startK = nextStep === 2 ? 2 : 0;
    } else if (nextStep !== this._lastStep) {
      this._startK = this._currentK;
    }
    this._lastStep = this._step;
    this._step = nextStep;
  },

  _ease(u) {
    const c = Math.max(0, Math.min(1, u));
    return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
  },

  _evalK(step, tau, startK) {
    if (step <= 0) {
      return 0;
    }

    if (step === 1) {
      if (startK > 1.25 && startK <= 4.05) {
        if (tau < 1.2) {
          return startK + (2 - startK) * this._ease(tau / 1.2);
        }
        return 2;
      }
      if (tau < 0.28) return startK;
      if (tau < 1.48) {
        return startK + (1 - startK) * this._ease((tau - 0.28) / 1.2);
      }
      if (tau < 3.12) return 1;
      if (tau < 4.32) {
        return 1 + this._ease((tau - 3.12) / 1.2);
      }
      return 2;
    }

    const firstDur = Math.max(0.95, Math.min(2.1, Math.abs(3 - startK) * 1.15));
    const t1 = firstDur;
    const t2 = t1 + 1.65;
    const t3 = t2 + 1.2;
    const t4 = t3 + 3.0;

    if (tau < t1) {
      return startK + (3 - startK) * this._ease(tau / firstDur);
    }
    if (tau < t2) return 3;
    if (tau < t3) {
      return 3 + this._ease((tau - t2) / 1.2);
    }
    if (tau < t4) return 4;

    const cycleLen = 15.8;
    const ct = (tau - t4) % cycleLen;
    if (ct < 2.6) {
      return 4 - 4 * this._ease(ct / 2.6);
    }
    if (ct < 4.0) return 0;
    if (ct < 5.2) return this._ease((ct - 4.0) / 1.2);
    if (ct < 6.6) return 1;
    if (ct < 7.8) return 1 + this._ease((ct - 6.6) / 1.2);
    if (ct < 9.2) return 2;
    if (ct < 10.4) return 2 + this._ease((ct - 9.2) / 1.2);
    if (ct < 11.8) return 3;
    if (ct < 13.0) return 3 + this._ease((ct - 11.8) / 1.2);
    return 4;
  },

  _matchAlpha(k) {
    const nearestEven = Math.round(k / 2) * 2;
    const dist = Math.abs(k - nearestEven);
    const band = 0.14;
    if (dist >= band) return 0;
    const u = 1 - dist / band;
    return u * u * (3 - 2 * u);
  },

  _setPip(el, active) {
    if (!el) return;
    if (active) {
      el.setAttribute('fill', 'var(--sk-accent)');
      el.setAttribute('stroke', 'var(--sk-navy)');
    } else {
      el.setAttribute('fill', 'var(--sk-card)');
      el.setAttribute('stroke', 'var(--sk-navy)');
    }
  },

  _inkPath(x0, x1, yBase, bottomY, t, freq, phase, amp) {
    const span = x1 - x0;
    const step = span / 4;
    const y1 = yBase + Math.sin(t * freq + phase) * amp;
    const y2 = yBase + Math.sin(t * freq + phase + 1.5) * amp;
    const y3 = yBase + Math.sin(t * freq + phase + 3.0) * amp;
    const y4 = yBase + Math.sin(t * freq + phase + 4.5) * amp;
    const y5 = yBase + Math.sin(t * freq + phase + 6.0) * amp;
    return (
      'M' + x0.toFixed(1) + ' ' + y1.toFixed(2) +
      ' Q' + (x0 + step * 0.5).toFixed(1) + ' ' + (y1 - amp * 0.85).toFixed(2) +
      ' ' + (x0 + step).toFixed(1) + ' ' + y2.toFixed(2) +
      ' T' + (x0 + step * 2).toFixed(1) + ' ' + y3.toFixed(2) +
      ' T' + (x0 + step * 3).toFixed(1) + ' ' + y4.toFixed(2) +
      ' T' + (x0 + step * 4).toFixed(1) + ' ' + y5.toFixed(2) +
      ' V' + bottomY + ' H' + x0.toFixed(1) + ' Z'
    );
  },

  draw(api, t) {
    const els = this._els;
    if (!els || !els.stencil) return;

    const tau = Math.max(0, t - (api.stepStarted || 0));
    const k = this._evalK(this._step, tau, this._startK);
    const prevK = this._currentK;
    this._currentK = k;
    this._hasDrawn = true;

    const spacing = 108;
    const dx = k * spacing;
    const speed = Math.abs(k - prevK);

    els.stencil.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');

    const wheelDeg = (dx / 12) * (180 / Math.PI);
    const wheelXs = [372, 1076, 372, 1076];
    const wheelYs = [512, 512, 692, 692];
    for (let i = 0; i < 4; i += 1) {
      if (els.wheels[i]) {
        els.wheels[i].setAttribute(
          'transform',
          'translate(' + wheelXs[i] + ' ' + wheelYs[i] + ') rotate(' + wheelDeg.toFixed(1) + ')'
        );
      }
    }

    const match = this._matchAlpha(k);
    const pulse = 0.84 + 0.16 * Math.sin(t * 2.8);
    if (els.amber) {
      els.amber.setAttribute('opacity', (match * pulse).toFixed(3));
    }

    if (els.gaugeFill) {
      const fillW = Math.max(0, Math.min(432, dx));
      els.gaugeFill.setAttribute('width', fillW.toFixed(2));
    }
    if (els.gaugePointer) {
      els.gaugePointer.setAttribute('transform', 'translate(' + (724 + dx).toFixed(2) + ' 0)');
    }
    if (els.pointerDot) {
      els.pointerDot.setAttribute('fill', match > 0.5 ? 'var(--sk-accent)' : 'var(--sk-card)');
    }

    this._setPip(els.pip0, match > 0.5 && Math.abs(k - 0) < 0.25);
    this._setPip(els.pip2, match > 0.5 && Math.abs(k - 2) < 0.25);
    this._setPip(els.pip4, match > 0.5 && Math.abs(k - 4) < 0.25);

    const gripX = 1154 + dx;
    const gripY = 606;
    const breathTilt = speed < 0.002 ? Math.sin(t * 1.15) * 1.3 : 0;
    const wristX = gripX + 20;
    const wristY = gripY + 34;
    const elbowX = 1488 + (dx - 216) * 0.34;
    const elbowY = 932;
    const armDeg = Math.atan2(elbowY - wristY, elbowX - wristX) * (180 / Math.PI);

    if (els.forearm) {
      els.forearm.setAttribute(
        'transform',
        'translate(' + wristX.toFixed(2) + ' ' + wristY.toFixed(2) + ') rotate(' + armDeg.toFixed(2) + ')'
      );
    }
    if (els.hand) {
      els.hand.setAttribute(
        'transform',
        'translate(' + gripX.toFixed(2) + ' ' + gripY.toFixed(2) + ') rotate(' + breathTilt.toFixed(2) + ')'
      );
    }

    const printDefs = [
      { x: 1736, y: 472, freq: 0.78, phase: 0.0, amp: 2.3 },
      { x: 1838, y: 472, freq: 0.94, phase: 1.7, amp: 2.0 },
      { x: 1736, y: 590, freq: 0.71, phase: 3.1, amp: 2.5 },
      { x: 1838, y: 590, freq: 0.87, phase: 4.6, amp: 1.9 },
    ];
    for (let i = 0; i < 4; i += 1) {
      const p = printDefs[i];
      if (els.prints[i]) {
        const ang = Math.sin(t * p.freq + p.phase) * p.amp + Math.sin(t * p.freq * 2.1 + p.phase) * 0.45;
        els.prints[i].setAttribute(
          'transform',
          'translate(' + p.x + ' ' + p.y + ') rotate(' + ang.toFixed(2) + ')'
        );
      }
    }

    if (els.ink1) {
      els.ink1.setAttribute('d', this._inkPath(40, 122, 560, 574, t, 1.38, 0.2, 1.7));
    }
    if (els.ink2) {
      els.ink2.setAttribute('d', this._inkPath(140, 214, 586, 598, t, 1.66, 2.3, 1.5));
    }
    if (els.paddle) {
      const sway = Math.sin(t * 0.64 + 0.8) * 1.4;
      els.paddle.setAttribute('transform', 'translate(81 560) rotate(' + sway.toFixed(2) + ')');
    }
  },

  dispose() {
    if (this._created) {
      for (let i = 0; i < this._created.length; i += 1) {
        const node = this._created[i];
        if (node && node.parentNode) node.parentNode.removeChild(node);
      }
    }
    this._created = null;
    this._els = null;
  },
});
