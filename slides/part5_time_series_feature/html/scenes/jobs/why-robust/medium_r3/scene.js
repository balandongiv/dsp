Scene.register('why-robust', {
  setup(api) {
    const svg = api.slide.querySelector('#why-robust-svg');
    if (!svg) return;

    const NS = 'http://www.w3.org/2000/svg';
    const q = (id) => api.slide.querySelector('#why-robust-' + id);

    // Populate paper sprocket holes cleanly once in setup
    const sprocketGroup = q('sprocket-holes');
    if (sprocketGroup && sprocketGroup.childNodes.length === 0) {
      const frag = document.createDocumentFragment();
      for (let x = 528; x <= 1752; x += 28) {
        const topHole = document.createElementNS(NS, 'circle');
        topHole.setAttribute('cx', String(x));
        topHole.setAttribute('cy', '620');
        topHole.setAttribute('r', '3.6');
        frag.appendChild(topHole);

        const botHole = document.createElementNS(NS, 'circle');
        botHole.setAttribute('cx', String(x));
        botHole.setAttribute('cy', '774');
        botHole.setAttribute('r', '3.6');
        frag.appendChild(botHole);
      }
      sprocketGroup.appendChild(frag);
    }

    // Parse exact voltage trace vertices for pixel-accurate stylus tracking
    const traceEl = q('trace');
    const tracePts = [];
    if (traceEl) {
      const raw = (traceEl.getAttribute('points') || '').trim().split(/\s+/);
      for (let i = 0; i < raw.length; i++) {
        const pair = raw[i].split(',');
        if (pair.length === 2) {
          const px = parseFloat(pair[0]);
          const py = parseFloat(pair[1]);
          if (!Number.isNaN(px) && !Number.isNaN(py)) {
            tracePts.push({ x: px, y: py });
          }
        }
      }
    }

    // Coaxial cable path for subtle traveling signal bead
    const cableEl = q('coax-cable');
    const cableLen = cableEl && typeof cableEl.getTotalLength === 'function'
      ? cableEl.getTotalLength()
      : 0;

    this._state = {
      step: 1,
      step2Start: null,
      step3Start: null,
      tracePts,
      cableEl,
      cableLen,
      // Cached DOM references
      head: q('head'),
      stylusDot: q('stylus-dot'),
      spikeRing: q('spike-ring'),
      cursorLine: q('cursor-line'),
      chunkFillsGroup: q('chunk-fills'),
      chunks: [q('chunk-0'), q('chunk-1'), q('chunk-2'), q('chunk-3'), q('chunk-4')],
      perforations: q('perforations'),
      bracket: q('chunks-bracket'),
      bandFill: q('band-fill'),
      bandTop: q('band-top'),
      bandBot: q('band-bot'),
      bandCalL: q('band-cal-l'),
      bandCalR: q('band-cal-r'),
      gaugeLed: q('gauge-led'),
      recorderLed: q('recorder-led'),
      rollerL: q('roller-left'),
      rollerR: q('roller-right'),
      driveDial: q('drive-dial'),
      meniscus: q('meniscus'),
      meniscusLine: q('meniscus-line'),
      tipPulse: q('tip-pulse'),
      cablePulse: q('cable-pulse')
    };

    this._applyStepVisibility(1, 0, 0);
  },

  step(n, api) {
    const s = this._state;
    if (!s) return;
    const prev = s.step;
    s.step = n;

    const now = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    if (n >= 2 && prev < 2) {
      s.step2Start = now;
    } else if (n < 2) {
      s.step2Start = null;
    }

    if (n >= 3 && prev < 3) {
      s.step3Start = now;
    } else if (n < 3) {
      s.step3Start = null;
    }
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    const step = s.step;

    // 1. MAIN MOVEMENT: Reading head carriage sweeps evenly left to right across the 5 chunks
    // Sweep: 10.0 s at constant 125 px/s (2.0 s per chunk), then 1.0 s smooth mechanical return
    const X_START = 515;
    const X_END = 1765;
    const SPAN = X_END - X_START; // 1250 px
    const SWEEP_DUR = 10.0;
    const RETURN_DUR = 1.0;
    const CYCLE = SWEEP_DUR + RETURN_DUR;

    const cycT = ((t % CYCLE) + CYCLE) % CYCLE;
    let headX = X_START;
    let returning = false;
    let returnLift = 0;

    if (cycT <= SWEEP_DUR) {
      const u = cycT / SWEEP_DUR;
      headX = X_START + u * SPAN;
    } else {
      returning = true;
      const r = (cycT - SWEEP_DUR) / RETURN_DUR;
      // Smoothstep return
      const eased = r * r * (3 - 2 * r);
      headX = X_END - eased * SPAN;
      returnLift = Math.sin(r * Math.PI);
    }

    if (s.head) {
      s.head.setAttribute('transform', 'translate(' + headX.toFixed(2) + ' 0)');
    }

    // Sample exact trace y at headX
    const traceY = this._sampleTraceY(s.tracePts, headX);
    const BASELINE = 708;
    const deviation = Math.abs(traceY - BASELINE);
    const isOnSpike = !returning && deviation > 24;

    if (s.stylusDot) {
      const dotY = returning ? BASELINE - returnLift * 10 : traceY;
      s.stylusDot.setAttribute('cy', dotY.toFixed(2));
      s.stylusDot.setAttribute('opacity', returning ? '0.45' : '1');
    }

    if (s.cursorLine) {
      s.cursorLine.setAttribute('opacity', returning ? '0.35' : '0.95');
    }

    // Step 2+ reveal factor (smooth fade-in without jump)
    const step2Fade = step >= 2
      ? (s.step2Start === null ? 1 : Math.min(1, Math.max(0, (t - s.step2Start) / 0.45)))
      : 0;
    const step3Fade = step >= 3
      ? (s.step3Start === null ? 1 : Math.min(1, Math.max(0, (t - s.step3Start) / 0.45)))
      : 0;

    this._applyStepVisibility(step, step2Fade, step3Fade);

    // Chunk illumination (active in Step 2 and Step 3 as head crosses each of the 5 chunks)
    const activeChunk = Math.max(0, Math.min(4, Math.floor((headX - X_START) / 250)));
    for (let i = 0; i < 5; i++) {
      const rect = s.chunks[i];
      if (!rect) continue;
      if (step >= 2 && !returning && i === activeChunk) {
        // Gentle breathing highlight on the chunk currently being read
        const chunkLocal = ((headX - X_START) - i * 250) / 250;
        const edgeSoft = Math.min(1, chunkLocal * 8, (1 - chunkLocal) * 8);
        const op = (0.58 + 0.14 * edgeSoft) * step2Fade;
        rect.setAttribute('opacity', op.toFixed(3));
      } else {
        rect.setAttribute('opacity', '0');
      }
    }

    // Step 3 spike-passing ring on stylus (draws eye to tall spike while noise band stays calm)
    if (s.spikeRing) {
      if (step >= 3 && isOnSpike) {
        const strength = Math.min(1, (deviation - 24) / 48);
        const radius = 10 + strength * 10;
        s.spikeRing.setAttribute('cy', traceY.toFixed(2));
        s.spikeRing.setAttribute('r', radius.toFixed(2));
        s.spikeRing.setAttribute('opacity', (0.78 * strength * step3Fade).toFixed(3));
      } else {
        s.spikeRing.setAttribute('opacity', '0');
      }
    }

    // 2. CONSEQUENCE MOVEMENT: Calm horizontal thin band in 'Noise estimate' gauge
    // Deliberately stays calm and unperturbed even when tall spikes pass under the head!
    const calmHalf = 11.0
      + 0.75 * Math.sin(t * 0.95)
      + 0.35 * Math.sin(t * 2.1 + 1.2);
    const bandCenter = 404 + 0.4 * Math.sin(t * 0.65);
    const yTop = bandCenter - calmHalf;
    const yBot = bandCenter + calmHalf;

    if (s.bandFill) {
      s.bandFill.setAttribute('y', yTop.toFixed(2));
      s.bandFill.setAttribute('height', (yBot - yTop).toFixed(2));
    }
    if (s.bandTop) {
      s.bandTop.setAttribute('y1', yTop.toFixed(2));
      s.bandTop.setAttribute('y2', yTop.toFixed(2));
    }
    if (s.bandBot) {
      s.bandBot.setAttribute('y1', yBot.toFixed(2));
      s.bandBot.setAttribute('y2', yBot.toFixed(2));
    }
    if (s.bandCalL) {
      s.bandCalL.setAttribute('y1', yTop.toFixed(2));
      s.bandCalL.setAttribute('y2', yBot.toFixed(2));
    }
    if (s.bandCalR) {
      s.bandCalR.setAttribute('y1', yTop.toFixed(2));
      s.bandCalR.setAttribute('y2', yBot.toFixed(2));
    }

    // 3. QUIET AMBIENT MOVEMENTS: Rollers, bath meniscus ripple, electrode tip & coax pulse
    const rollerAngle = (t * 28) % 360;
    if (s.rollerL) {
      s.rollerL.setAttribute('transform', 'translate(506 808) rotate(' + rollerAngle.toFixed(1) + ')');
    }
    if (s.rollerR) {
      s.rollerR.setAttribute('transform', 'translate(1774 808) rotate(' + rollerAngle.toFixed(1) + ')');
    }
    if (s.driveDial) {
      const dialDeg = Math.sin(t * 0.5) * 14;
      s.driveDial.setAttribute('transform', 'rotate(' + dialDeg.toFixed(1) + ' 1857 648)');
    }

    // Gentle fluid meniscus ripple in the neural dish
    const waveA = 724 + 2.2 * Math.sin(t * 1.4);
    const waveB = 724 - 2.2 * Math.sin(t * 1.4 + 0.8);
    const menD = 'M54 724 Q96 ' + waveA.toFixed(2) + ' 141 724 T228 ' + waveB.toFixed(2);
    if (s.meniscus) {
      s.meniscus.setAttribute('d', menD + ' L228 738 L54 738 Z');
    }
    if (s.meniscusLine) {
      s.meniscusLine.setAttribute('d', menD);
    }

    // Subtle neural electrode tip sensing pulse
    if (s.tipPulse) {
      const pulsePhase = (t * 0.55) % 1;
      const rTip = 4 + pulsePhase * 8;
      const opTip = (1 - pulsePhase) * 0.55;
      s.tipPulse.setAttribute('r', rTip.toFixed(2));
      s.tipPulse.setAttribute('opacity', opTip.toFixed(3));
    }

    // Quiet traveling signal bead along coaxial cable from electrode to recorder
    if (s.cablePulse && s.cableEl && s.cableLen > 0) {
      const frac = (t * 0.38) % 1;
      const pt = s.cableEl.getPointAtLength(frac * s.cableLen);
      s.cablePulse.setAttribute('cx', pt.x.toFixed(2));
      s.cablePulse.setAttribute('cy', pt.y.toFixed(2));
      const edgeFade = Math.min(1, frac * 6, (1 - frac) * 6);
      s.cablePulse.setAttribute('opacity', (0.85 * edgeFade).toFixed(3));
    }

    // Subtle breathing on indicator LEDs
    const ledOp = 0.72 + 0.28 * Math.sin(t * 2.4);
    if (s.gaugeLed) {
      s.gaugeLed.setAttribute('opacity', ledOp.toFixed(3));
    }
    if (s.recorderLed) {
      s.recorderLed.setAttribute('opacity', (0.78 + 0.22 * Math.sin(t * 1.9 + 1.0)).toFixed(3));
    }
  },

  _applyStepVisibility(step, step2Fade, step3Fade) {
    const s = this._state;
    if (!s) return;
    const v2 = step >= 2 ? step2Fade.toFixed(3) : '0';
    if (s.chunkFillsGroup) s.chunkFillsGroup.setAttribute('opacity', v2);
    if (s.perforations) s.perforations.setAttribute('opacity', v2);
    if (s.bracket) s.bracket.setAttribute('opacity', v2);
  },

  _sampleTraceY(pts, x) {
    if (!pts || pts.length === 0) return 708;
    if (x <= pts[0].x) return pts[0].y;
    const last = pts[pts.length - 1];
    if (x >= last.x) return last.y;

    // Binary search for segment containing x
    let lo = 0;
    let hi = pts.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (pts[mid].x <= x) lo = mid;
      else hi = mid;
    }
    const a = pts[lo];
    const b = pts[hi];
    const dx = b.x - a.x;
    if (dx <= 0.0001) return a.y;
    const f = (x - a.x) / dx;
    return a.y + (b.y - a.y) * f;
  },

  dispose() {
    this._state = null;
  }
});
