Scene.register('doorway-limit', {
  _els: null,
  _step: 1,
  _prevStep: 0,
  _rollers: null,
  _cleatSpacing: 60,
  _beltSpeed: 80,      // px/s left to right
  _loopSpan: 2160,     // 3 hats spaced 720 px apart across [-120, 2040)
  _loopStart: -120,
  _rollerRadius: 10.5, // matches inner channel y=807..831 (height 24, center y=819)
  _openingLeft: 684,
  _openingRight: 1012,

  // Hat specs match exact SVG geometry & half-widths at ceiling line y=670
  _hats: [
    { key: '3', offset: 248, halfW: 53.0, pivotX: -42, pivotY: 764, ampDeg: 1.9, freq: 1.45, phase: 0.4 },
    { key: '2', offset: 968, halfW: 55.3, pivotX: 38,  pivotY: 766, ampDeg: 1.6, freq: 1.25, phase: 2.1 },
    { key: '1', offset: 1688, halfW: 54.2, pivotX: -40, pivotY: 768, ampDeg: 1.75, freq: 1.6, phase: 4.0 },
  ],

  // Calm independent workshop ribbon phases
  _ribbons: [
    { id: 'ribbon-l1', px: 414, py: 487, amp: 3.4, freq: 0.54, phase: 0.2 },
    { id: 'ribbon-l2', px: 374, py: 468, amp: 3.8, freq: 0.43, phase: 1.9 },
    { id: 'ribbon-l3', px: 418, py: 708, amp: 2.8, freq: 0.49, phase: 3.1 },
    { id: 'ribbon-l4', px: 449, py: 708, amp: 3.2, freq: 0.61, phase: 4.7 },
    { id: 'ribbon-r1', px: 1725, py: 628, amp: 2.5, freq: 0.39, phase: 0.8 },
    { id: 'ribbon-r2', px: 1759, py: 628, amp: 3.1, freq: 0.52, phase: 2.5 },
    { id: 'ribbon-r3', px: 1793, py: 628, amp: 2.3, freq: 0.34, phase: 4.2 },
  ],

  _svgEl(tag, attrs) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs) {
      el.setAttribute(k, String(attrs[k]));
    }
    return el;
  },

  _clear(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  },

  _easeOutCubic(u) {
    const inv = 1 - u;
    return 1 - inv * inv * inv;
  },

  _wrapX(offset, t) {
    const span = this._loopSpan;
    const raw = (offset + this._beltSpeed * t) % span;
    const pos = raw < 0 ? raw + span : raw;
    return this._loopStart + pos;
  },

  setup(api) {
    const slide = api.slide;
    const q = (id) => slide.querySelector('#doorway-limit-' + id);

    const els = {
      step2Overlay: q('step2-overlay'),
      markBar: q('mark-bar'),
      cleats: q('cleats'),
      rollers: q('rollers'),
      lampLeftShade: q('lamp-left-shade'),
      lampRightShade: q('lamp-right-shade'),
      hats: this._hats.map((spec) => ({
        spec,
        real: q('hat-' + spec.key),
        ghost: q('ghost-' + spec.key),
        feather: q('feather-' + spec.key),
        ghostFeather: q('ghost-feather-' + spec.key),
      })),
      ribbons: this._ribbons.map((spec) => ({
        spec,
        el: q(spec.id),
      })),
    };

    // Build moving top belt cleats once (1 group shifted smoothly per frame)
    if (els.cleats) {
      this._clear(els.cleats);
      const spacing = this._cleatSpacing;
      for (let x = -spacing * 2; x <= 1920 + spacing * 2; x += spacing) {
        els.cleats.appendChild(this._svgEl('rect', {
          x: x,
          y: 798,
          width: 24,
          height: 7,
          rx: 2,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
        }));
      }
    }

    // Build conveyor belt rollers once inside the channel (y=819 center)
    const rollers = [];
    if (els.rollers) {
      this._clear(els.rollers);
      const r = this._rollerRadius;
      const cy = 819;
      for (let cx = 24; cx <= 1940; cx += 120) {
        const g = this._svgEl('g', {
          transform: 'translate(' + cx + ' ' + cy + ')',
        });
        g.appendChild(this._svgEl('circle', {
          cx: 0,
          cy: 0,
          r: r,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }));
        const rot = this._svgEl('g', {});
        rot.appendChild(this._svgEl('line', {
          x1: -(r - 3),
          y1: 0,
          x2: r - 3,
          y2: 0,
          stroke: 'var(--sk-pale)',
          'stroke-width': 2,
          'stroke-linecap': 'round',
        }));
        rot.appendChild(this._svgEl('line', {
          x1: 0,
          y1: -(r - 3),
          x2: 0,
          y2: r - 3,
          stroke: 'var(--sk-pale)',
          'stroke-width': 2,
          'stroke-linecap': 'round',
        }));
        rot.appendChild(this._svgEl('circle', {
          cx: 0,
          cy: 0,
          r: 3.4,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
        }));
        g.appendChild(rot);
        els.rollers.appendChild(g);
        rollers.push(rot);
      }
    }

    this._els = els;
    this._rollers = rollers;
    this._step = 1;
    this._prevStep = 0;

    // Paint initial coherent frame immediately
    this.draw(api, 0, 0);
  },

  step(n, api) {
    this._prevStep = this._step;
    this._step = n;
    this._jumpedDirect = (this._prevStep === 0 && n >= 2);
  },

  draw(api, t) {
    const els = this._els;
    if (!els) return;

    const time = Math.max(0, t || 0);
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;

    // 1. Conveyor belt cleats travel smoothly left-to-right (1 transform)
    if (els.cleats) {
      const shift = (this._beltSpeed * time) % this._cleatSpacing;
      els.cleats.setAttribute('transform', 'translate(' + shift.toFixed(2) + ' 0)');
    }

    // 2. All rollers rotate at exact belt surface angular velocity omega = v / r
    const angleDeg = ((this._beltSpeed * time) / this._rollerRadius) * (180 / Math.PI);
    const normDeg = angleDeg % 360;
    const rollers = this._rollers;
    if (rollers) {
      const rotStr = 'rotate(' + normDeg.toFixed(2) + ')';
      for (let i = 0; i < rollers.length; i++) {
        rollers[i].setAttribute('transform', rotStr);
      }
    }

    // 3. Hats & clipped dashed shutter silhouettes advance in exact lockstep
    let bestMarkLeft = null;
    let bestMarkRight = null;
    const openL = this._openingLeft;
    const openR = this._openingRight;

    for (let i = 0; i < els.hats.length; i++) {
      const item = els.hats[i];
      const spec = item.spec;
      const hx = this._wrapX(spec.offset, time);
      const tx = 'translate(' + hx.toFixed(2) + ' 0)';

      if (item.real) item.real.setAttribute('transform', tx);
      if (item.ghost) item.ghost.setAttribute('transform', tx);

      // Gentle air-drag sway on each hat's plume feather (individual phase)
      const fDeg = Math.sin(time * spec.freq + spec.phase) * spec.ampDeg;
      const fRot = 'rotate(' + fDeg.toFixed(2) + ' ' + spec.pivotX + ' ' + spec.pivotY + ')';
      if (item.feather) item.feather.setAttribute('transform', fRot);
      if (item.ghostFeather) item.ghostFeather.setAttribute('transform', fRot);

      // Check crown intersection with doorway ceiling edge (y=670)
      const cL = hx - spec.halfW;
      const cR = hx + spec.halfW;
      const hitL = Math.max(openL, cL);
      const hitR = Math.min(openR, cR);
      if (hitR > hitL) {
        bestMarkLeft = bestMarkLeft === null ? hitL : Math.min(bestMarkLeft, hitL);
        bestMarkRight = bestMarkRight === null ? hitR : Math.max(bestMarkRight, hitR);
      }
    }

    // 4. Consequence: top-edge contact mark indicator locked strictly at y=670
    if (els.markBar) {
      if (bestMarkLeft !== null && bestMarkRight !== null) {
        els.markBar.setAttribute('x', bestMarkLeft.toFixed(2));
        els.markBar.setAttribute('width', (bestMarkRight - bestMarkLeft).toFixed(2));
        els.markBar.setAttribute('opacity', '1');
      } else {
        els.markBar.setAttribute('opacity', '0');
      }
    }

    // 5. Step 2 reveal: dashed hidden-height silhouettes + datum line + label
    if (els.step2Overlay) {
      if (this._step >= 2) {
        let alpha = 1;
        if (!this._jumpedDirect) {
          const elapsed = Math.max(0, time - stepStarted);
          if (elapsed < 0.6) {
            alpha = this._easeOutCubic(elapsed / 0.6);
          }
        }
        els.step2Overlay.setAttribute('opacity', alpha.toFixed(3));
      } else {
        // Never visible before Step 2, not even pale
        els.step2Overlay.setAttribute('opacity', '0');
      }
    }

    // 6. Quiet ambient motion: trailing workshop ribbons drift in soft air currents
    for (let i = 0; i < els.ribbons.length; i++) {
      const rItem = els.ribbons[i];
      if (!rItem.el) continue;
      const rs = rItem.spec;
      const deg = Math.sin(time * rs.freq + rs.phase) * rs.amp
        + Math.sin(time * (rs.freq * 1.9) + rs.phase * 0.7) * (rs.amp * 0.28);
      rItem.el.setAttribute('transform', 'rotate(' + deg.toFixed(2) + ' ' + rs.px + ' ' + rs.py + ')');
    }

    // 7. Quiet ambient motion: subtle micro-sway on the two mounted workshop lamp shades
    if (els.lampLeftShade) {
      const lDeg = Math.sin(time * 0.42 + 0.5) * 0.9;
      els.lampLeftShade.setAttribute('transform', 'rotate(' + lDeg.toFixed(2) + ' 544 474)');
    }
    if (els.lampRightShade) {
      const rDeg = Math.sin(time * 0.35 + 2.2) * 0.8;
      els.lampRightShade.setAttribute('transform', 'rotate(' + rDeg.toFixed(2) + ' 1860 454)');
    }
  },

  dispose() {
    this._els = null;
    this._rollers = null;
  },
});
