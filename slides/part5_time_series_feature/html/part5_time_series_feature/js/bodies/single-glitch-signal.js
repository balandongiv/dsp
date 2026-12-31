(() => {
  'use strict';

  const kit = MotionKit;
  const rate = 10000 / 30;
  const glitch = 5000;
  const records = [Signals.healthy, Signals.glitch, Signals.early];
  const titles = ['Healthy', 'One glitch', 'Early fault'];
  const measured = (data, i) => {
    const {rms, kurtosis, crestFactor} = kit.features(data);
    return [[rms, 2], [kurtosis, i === 0 ? 2 : 1], [crestFactor, 1]];
  };
  const stats = records.map(measured);
  const impacts = Array.from({length: 50}, (_, i) => 50 + 200 * i);
  let scene;
  let captions;
  let paintBearing;
  let overview;
  let scope;
  let staticKey;

  function overviewImage(s, width, height) {
    if (overview?.w === width && overview.h === height && overview.px === s.px) return overview;
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * s.px);
    canvas.height = Math.round(height * s.px * 3);
    const ctx = canvas.getContext('2d');
    ctx.scale(s.px, s.px);
    for (let i = 0; i < records.length; i++) {
      const y = i * height;
      kit.card(ctx, s.art, 1, y + 1, width - 2, height - 2, {active: true, radius: height * 0.17});
      const box = {x: 0, y, w: width, h: height};
      const data = records[i];
      kit.envelope({...s, ctx}, data, box, 0, data.length, {min: -11, max: 27, weight: Math.max(1, s.label / 15)});
      ctx.fillStyle = s.amber;
      if (i === 1) kit.dot(ctx, width * glitch / data.length, y + height * 0.22, height * 0.18);
      if (i === 2) {
        for (const hit of impacts) {
          ctx.fillRect(width * hit / data.length, y + height * 0.15, Math.max(1, height * 0.045), height * 0.22);
        }
      }
    }
    overview = {canvas, w: width, h: height, px: s.px};
    return overview;
  }

  function drawOverview(s, box, i, sample, fill) {
    const {ctx, art} = s;
    const {x, y, w, h} = box;
    const raster = overviewImage(s, w, h).canvas;
    const sourceY = i * raster.height / 3;
    if (fill < 1) {
      kit.card(ctx, art, x, y, w, h, {active: true, radius: h * 0.17});
      const alpha = ctx.globalAlpha;
      ctx.globalAlpha = alpha * 0.45;
      ctx.drawImage(raster, 0, sourceY, raster.width, raster.height / 3, x, y, w, h);
      ctx.globalAlpha = alpha;
    }
    if (fill > 0.001) {
      ctx.drawImage(raster, 0, sourceY, raster.width * fill, raster.height / 3, x, y, w * fill, h);
    }
    const end = kit.glitchSample(sample);
    const from = end - kit.glitchSpan + 1;
    const segment = (left, right) => {
      ctx.lineWidth = Math.max(1.4, s.label * 0.055);
      kit.rounded(ctx, x + w * left / 10000, y, w * (right - left) / 10000, h, h * 0.12, null, art.line);
    };
    if (from < kit.glitchStart) {
      segment(from + kit.glitchLength, kit.glitchStart + kit.glitchLength);
      segment(kit.glitchStart, end + 1);
    } else {
      segment(from, end + 1);
    }
  }

  function drawScope(s, box, i, sample) {
    const {ctx, blue, amber} = s;
    const {x, y, w, h} = box;
    const data = records[i];
    const last = Math.floor(sample);
    const scale = h / 38;
    const middle = y + 27 * scale;
    if (scope?.width !== w || scope.height !== h || scope.px !== s.px) {
      const paint = kit.loopEnvelope(s, records, w, h, kit.glitchStart, kit.glitchLength, kit.glitchSpan,
        s.art.readout, [-11, 27]);
      scope = {width: w, height: h, px: s.px, paint};
    }
    scope.paint(box, i, sample);
    const point = (offset, value, color, r) => {
      ctx.fillStyle = color;
      kit.dot(ctx, x + w * offset / kit.glitchSpan, middle - value * scale, r);
    };
    if (i === 2) {
      for (let lag = kit.mod(last - 50, 200); lag < kit.glitchSpan; lag += 200) {
        point(kit.glitchSpan - lag, data[kit.glitchSample(last - lag)], amber, s.label * 0.17);
      }
    }
    if (i === 1) {
      const lag = kit.mod(kit.glitchSample(last) - glitch, kit.glitchLength);
      if (lag < kit.glitchSpan) point(kit.glitchSpan - lag, data[glitch], amber, s.label * 0.17);
    }
    const active = i === 2 && kit.mod(last - 50, 200) < 12;
    point(kit.glitchSpan, data[kit.glitchSample(last)], active ? amber : blue, s.label * 0.17);
  }

  function drawComparison(s, sample, progress, stage, refresh, reading) {
    const {w, h, label: size} = s;
    const index = Math.min(stage - 1, 2);
    const u = w / 1920;
    const diameter = reading ? Math.min(w * 0.74, h * 0.43) : 600 * u;
    const left = reading ? 0 : 600 * u;
    const top = reading ? diameter + size * 1.2 : 34 * u;
    const width = reading ? w : 1212 * u;
    const scopeTop = top + size * 1.12;
    const scopeHeight = reading ? h - scopeTop - size * 6.9 : 135 * u;
    const bearingX = reading ? (w - diameter) / 2 : -70 * u;
    const age = kit.mod(sample - 50, 200);
    const recoil = index === 2 ? Math.exp(-age / 22) * Math.cos(age * 0.34) : 0;
    const bearingY = (16 - 36 * Math.max(0, recoil)) * u;
    paintBearing(s, sample, index === 2 ? 'notch' : 'healthy', {
      x: bearingX, y: reading ? 0 : bearingY, w: diameter, h: diameter,
    });
    drawScope(s, {x: left, y: scopeTop, w: width, h: scopeHeight}, index, sample);
    const offset = reading ? size * 7.6 : 0;
    for (let i = 0; i <= index; i++) {
      const y = reading ? h - size * (6.5 - i * 2.15) : (284 + i * 88) * u;
      const height = reading ? size * 1.85 : 14 * u;
      s.ctx.globalAlpha = i === index ? 1 : 0.55;
      drawOverview(s, {x: left + offset, y, w: width - offset, h: height}, i, sample, progress);
      s.ctx.globalAlpha = 1;
      if (refresh && reading) kit.label(captions, titles[i], left, y + height / 2, {size: size * 0.92});
    }
    if (!refresh) return;
    const labelY = top + size * 0.55;
    kit.label(captions, '0.1 s, slowed 30×', left, labelY, {size: size * 0.92});
    kit.label(captions, 'RMS in m/s²', left + width, labelY, {align: 'right', size: size * 0.92});
    const stripY = reading ? labelY : (253 + 88 * index) * u;
    kit.label(captions, '1 s', reading ? left + width / 2 : left + width, stripY, {
      align: reading ? 'center' : 'right',
    });
  }

  Scene.register('single-glitch-signal', {
    setup({slide, panel}) {
      scene = kit.surface(panel.querySelector('[data-scene]'));
      captions = kit.surface(panel.querySelector('[data-captions]'));
      paintBearing = kit.bearingPainter();
      staticKey = '';
      stats.forEach((values, i) => values.forEach(([value, decimals], j) => {
        slide.querySelector('[data-stat="' + i + '-' + j + '"]').textContent = value.toFixed(decimals);
      }));
    },
    step(n, api) {
      api.stage = n;
    },
    draw(api, t) {
      if (!scene.measure()) return;
      const reading = api.reading();
      const {w, h} = scene;
      scene.canvas.dataset.importantRegions = reading ? '[[0,0,1,1]]' :
        '[[0,0.032,0.29,1],[0.3125,0.05,0.944,0.344],[0.3125,0.447,0.944,0.472],[0.3125,0.586,0.944,0.611],[0.3125,0.725,0.944,0.75]]';
      const sample = 4940 + t * rate;
      const progress = 1;
      const key = [w, h, scene.px, progress, api.stage].join('|');
      const refresh = staticKey !== key && captions.measure();
      if (refresh) staticKey = key;
      drawComparison(scene, sample, progress, api.stage, refresh, reading);
    },
    dispose() {
      scene = captions = paintBearing = overview = scope = null;
    },
  });
})();
