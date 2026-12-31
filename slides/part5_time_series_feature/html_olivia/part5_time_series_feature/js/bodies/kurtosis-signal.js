(() => {
  'use strict';

  const kit = MotionKit;
  const records = [Signals.A, Signals.B, Signals.C];
  const statistics = records.map(kit.features);
  const titles = ['A smooth', 'B two impacts', 'C one-sided'];
  let scene;
  let captions;
  let captionKey;

  function lane(s, i, box, end, refresh) {
    const {ctx, label: size} = s;
    const {y, h, w} = box;
    const narrow = w < 650;
    const left = narrow ? 2 : size * 7.5;
    const right = w - size * 4.7;
    const middle = y + h / 2;
    const top = y + (narrow ? size * 1.6 : size * 0.26);
    const height = y + h - size * 0.26 - top;
    if (refresh) {
      kit.label(captions, titles[i], 2, narrow ? y + size * 0.64 : middle, {size: size * 0.92});
      kit.label(captions, statistics[i].kurtosis.toFixed(2), w - size * 2.1, middle, {
        size: size * 1.56, align: 'center', weight: 760,
      });
    }
    kit.stems(s, {x: left, y: top, w: right - left, h: height}, records[i], end, {
      accent: j => i > 0 && Math.abs(records[i][j]) === 4,
    });
    ctx.strokeStyle = s.ink;
    ctx.lineWidth = size * 0.065;
    kit.line(ctx, left, top + height / 2, right, top + height / 2);
    ctx.setLineDash([size * 0.35, size * 0.24]);
    ctx.strokeStyle = s.steel;
    for (const sign of [-1, 1]) {
      const at = top + height * (0.5 + sign * statistics[i].rms / 8);
      kit.line(ctx, left, at, right, at);
    }
    ctx.setLineDash([]);
  }

  function factory(s, x, y, w, h, t, impacts) {
    const {ctx, art} = s;
    const ground = y + h * 0.9;
    const ux = a => x + a * w;
    const uy = a => y + a * h;
    kit.hall(ctx, art, x, y, w, h);
    kit.machine(ctx, art, ux(0.57), uy(0.49), w * 0.33, h * 0.45, t * 5.8);
    const footfall = 0.5 - Math.cos(t * 1.1 + Number(impacts) * 1.8) / 2;
    kit.person(ctx, art, ux(0.12 + 0.33 * footfall), ground, Math.min(h * 0.52, s.label * 3.75), {phase: t * 8});
    const age = kit.mod(t + 0.12, 0.95);
    if (impacts && age < 0.34) {
      const length = Math.min(h * 0.10, w * 0.05);
      kit.shape(ctx, p => {
        for (let i = 0; i < 3; i++) {
          const angle = -1.26 + i * 0.51;
          const dx = Math.cos(angle);
          const dy = Math.sin(angle);
          const x1 = ux(0.85) + dx * h * age;
          const y1 = uy(0.63) + dy * h * age;
          p.moveTo(x1, y1);
          p.lineTo(x1 + dx * length, y1 + dy * length);
        }
      }, {stroke: art.accent, width: Math.max(2, h * 0.027)});
    }
  }

  function study(s, x0, y, t, refresh) {
    const {ctx, h, w, label: size, ink} = s;
    const x = x0 + size * 0.4;
    const gap = size * 0.75;
    const top = y + size * 1.68;
    const width = w - x - size * 0.4;

    if (refresh) kit.label(captions, 'Schematic study link', x, y + size * 0.61, {size: size * 0.86});
    ctx.strokeStyle = ink;
    ctx.lineWidth = Math.max(1.3, size * 0.06);
    const bracketY = y + size * 1.3;
    kit.line(ctx, x, bracketY, w - x, bracketY);
    kit.line(ctx, x, bracketY, x, bracketY + size * 0.22);
    kit.line(ctx, w - x, bracketY, w - x, bracketY + size * 0.22);
    if (w > 650) {
      const span = (width - gap) / 2;
      factory(s, x, top, span, h - top, t, false);
      factory(s, x + span + gap, top, span, h - top, t, true);
      return;
    }
    const height = (h - top - gap) / 2;
    factory(s, x, top, width, height, t, false);
    factory(s, x, top + height + gap, width, height, t, true);
  }

  Scene.register('kurtosis-signal', {
    setup({slide, panel}) {
      scene = kit.surface(panel.querySelector('[data-scene]'));
      captions = kit.surface(panel.querySelector('[data-captions]'));
      captionKey = '';
      slide.querySelectorAll('[data-k]').forEach((label, i) => {
        label.textContent = statistics[i].kurtosis.toFixed(2);
      });
    },
    step(n, api) {
      api.stage = n;

    },
    draw(api, t) {
      if (!scene.measure()) return;
      const {h, label: size} = scene;
      const show = api.stage === 2;
      const {w} = scene;
      const elapsed = t - api.stepStarted;
      const moving = !api.instantStep && !api.reading() && api.stage > 1 && elapsed < 0.55;
      const phase = moving ? elapsed / 0.55 : 1;
      const halls = phase < 0.5 ? !show : show;
      const offset = -h * (phase < 0.5 ? 2 * phase : 2 * (1 - phase));
      const key = [w, h, scene.px, halls].join('|');
      const refresh = captionKey !== key && captions.measure();
      if (refresh) captionKey = key;
      const shift = 'translateY(' + offset + 'px)';
      scene.canvas.style.transform = shift;
      captions.canvas.style.transform = shift;
      if (halls) {
        study(scene, 1, 0, t, refresh);
        return;
      }
      const head = size * 1.1;
      const laneHeight = (h - head) / 3;
      if (refresh) {
        kit.label(captions, 'RMS band ±2 m/s²', 1, size * 0.55, {size: size * 0.91});
        kit.label(captions, '8 samples', w - size * 4.7, size * 0.55, {align: 'right', size: size * 0.85});
        kit.label(captions, 'K', w - size * 2.1, size * 0.55, {align: 'center'});
      }
      for (let i = 0; i < 3; i++) {
        const y = head + i * laneHeight;
        lane(scene, i, {y, w, h: laneHeight}, 7 + t * 2.15, refresh);
      }
    },
    dispose() {
      scene.canvas.style.transform = '';
      captions.canvas.style.transform = '';
      scene = captions = null;
    },
  });
})();
