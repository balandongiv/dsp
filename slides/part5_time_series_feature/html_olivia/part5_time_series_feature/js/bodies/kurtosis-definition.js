(() => {
  'use strict';

  const kit = MotionKit;
  const samples = Signals.B;
  const {mean, sd, kurtosis} = kit.features(samples);
  const powers = samples.map(value => ((value - mean) / sd) ** 4);
  const sum = powers.reduce((total, value) => total + value, 0);
  const pace = 2.15;
  const holdUntil = 1.9; // step 2 stands still while its numbers travel, then the record runs on
  let scene;
  let flight;
  let canvas;
  let targets;
  let stage;
  let origin;
  let settleFrom;
  let held;
  let instant;
  let flying;
  let transferLayout;

  function position(t, began) {
    if (stage !== 2) return origin + (t - began) * pace;
    if (instant) return held + (t - began) * pace;
    if (t - began > holdUntil) return held + (t - began - holdUntil) * pace;
    const settle = kit.clamp((t - began) / 0.42, 0, 1);
    return held + (settleFrom - held) * (1 - settle) ** 2;
  }

  function getLayout(s, reading, final) {
    const {w, h, label: size} = s;
    if (!reading) {
      const u = w / 1704;
      return {
        left: 86 * u, plotWidth: 1120 * u, top: 370 * u, stemHeight: (final ? 108 : 168) * u,
        barTop: (final ? 538 : 602) * u, barBottom: (final ? 638 : 751) * u, reading, split: 1292 * u,
      };
    }
    const narrow = w < 515;
    const left = size * 1.35;
    const plotWidth = w * (reading ? (narrow ? 0.7 : 0.728) : 0.72) - left;
    const top = size * 1.65;
    const stemHeight = h * 0.29;
    const barTop = top + stemHeight + size * 2.35;
    const barBottom = h - size * 0.52;
    const split = w * (reading ? (narrow ? 0.72 : 0.755) : 0.75);
    return {left, plotWidth, top, stemHeight, barTop, barBottom, reading, split};
  }

  function drawWindow(s, layout, end, heldWindow) {
    const {ctx, label: size, grid, blue, amber} = s;
    const {left, plotWidth, top, stemHeight, barTop, barBottom} = layout;
    const right = left + plotWidth;
    if (layout.reading) kit.card(ctx, s.art, left, top - size * 0.26, plotWidth, stemHeight + size * 0.52, {active: true});
    kit.label(s, 'm/s²', layout.reading ? 1 : left + size * 0.3, layout.reading ? size * 0.57 : top + stemHeight - size * 0.62);
    for (const value of [4, 0, -4]) {
      const y = top + stemHeight * (4 - value) / 8;
      kit.label(s, String(value).replace('-', '−'), 1, y, {size: size * 0.89});
    }
    kit.stems(s, {x: left, w: plotWidth, y: top, h: stemHeight}, samples, end, {
      accent: i => powers[i] > 0,
    });
    const bracketY = top + stemHeight + size * 0.23;
    kit.window(s, left, right, bracketY, layout.reading ? 'Eight samples' : '');
    if (!layout.reading) {
      kit.label(s, 'Eight samples', right, bracketY + size * 0.75, {align: 'right'});
    }

    kit.label(s, 'Fourth power', layout.reading ? left : left + size * 4, barTop - size * 0.38);
    ctx.strokeStyle = grid;
    ctx.lineWidth = size * 0.055;
    for (const value of [16, 0]) {
      const y = value ? barTop : barBottom;
      kit.label(s, String(value), 1, y, {size: size * 0.89});
      kit.line(ctx, left, y, right, y);
    }
    const points = [];
    const half = plotWidth / 27;
    kit.stemPositions(end, samples.length, left, plotWidth, (i, x, age) => {
      const progress = heldWindow ? 1 : kit.clamp(age * 1.9, 0, 1);
      const height = Math.max(size * 0.12, (barBottom - barTop) * powers[i] * progress / 16);
      const x1 = Math.max(left, x - half);
      const x2 = Math.min(right, x + half);
      const y = barBottom - height;
      kit.rounded(ctx, x1, y, x2 - x1, height, Math.min(half * 0.2, height / 2), powers[i] ? amber : blue);
      if (powers[i]) points.push({x, y: y + size * 0.55, value: powers[i]});
    });
    return points;
  }

  function ruler(s, layout, elapsed) {
    const {ctx, w, h, label: size, blue, grid} = s;
    const left = layout.split;
    const width = w - left;
    const rail = left + width * (layout.reading ? 0.5 : 0.16);
    const top = layout.reading ? Math.max(h * 0.24, size * 2.65) : size * 2.7;
    const bottom = !layout.reading && stage === 4 ? h * 0.81 : h - size * (layout.reading ? 1.65 : 0.55);
    const y = value => bottom - value * (bottom - top) / 5;
    const progress = kit.clamp((elapsed - 1.36) / 0.4, 0, 1);
    const pointerValue = stage === 2 ? progress * kurtosis : kurtosis;
    const resultReady = stage >= 3 || stage === 2 && elapsed >= 1.76;
    const pulse = stage === 3 ? 0.5 + 0.5 * Math.cos(elapsed * 6.5) : 0;
    const big = Math.min(size * 1.66, width * 0.3);
    if (layout.reading) kit.card(ctx, s.art, left + 1, 1, width - 2, h - 2, {active: stage > 1, radius: size * 0.32});
    kit.label(s, 'K', layout.reading ? left + width / 2 : rail, size * 0.58, {align: 'center'});
    ctx.strokeStyle = grid;
    ctx.lineWidth = size * 0.11;
    kit.line(ctx, rail, top, rail, bottom);
    for (let tick = 0; tick <= 5; tick++) {
      const at = y(tick);
      ctx.strokeStyle = tick === 3 ? blue : grid;
      ctx.lineWidth = size * (tick === 3 ? 0.17 : 0.05);
      kit.line(ctx, rail - width * 0.11, at, rail + width * 0.09, at);
      kit.label(s, String(tick), rail - width * (layout.reading ? 0.2 : 0.11), at, {align: 'right', size: size * 0.82});
    }
    if (stage === 3) {
      ctx.strokeStyle = blue;
      ctx.lineWidth = Math.max(1.5, size * 0.12);
      ctx.globalAlpha = 0.25 + (1 - pulse) * 0.67;
      ctx.beginPath();
      ctx.arc(rail, y(3), size * (0.22 + pulse * 0.45), 0, Math.PI * 2);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    ctx.fillStyle = blue;
    kit.dot(ctx, rail, y(3), size * 0.105);
    const pointer = y(pointerValue);
    const valueX = layout.reading ? left + width * 0.5 : rail + width * 0.53;
    const valueY = layout.reading ? size * 1.79 : y(kurtosis);
    kit.label(s, resultReady ? kurtosis.toFixed(2) : '–', valueX, valueY, {
      align: 'center', size: big, weight: 760,
    });
    ctx.fillStyle = s.amber;
    ctx.beginPath();
    ctx.moveTo(rail + width * 0.025, pointer);
    ctx.lineTo(rail + width * 0.2, pointer - size * 0.31);
    ctx.lineTo(rail + width * 0.2, pointer + size * 0.31);
    ctx.closePath();
    if (stage > 1) ctx.fill();
    if (layout.reading && stage >= 3) {
      ctx.strokeStyle = s.amber;
      ctx.lineWidth = size * 0.08;
      const edge = rail + width * 0.31;
      kit.line(ctx, edge, y(3), edge, y(kurtosis));
      kit.line(ctx, edge - width * 0.08, y(3), edge, y(3));
      kit.line(ctx, edge - width * 0.08, y(kurtosis), edge, y(kurtosis));
    }
    return {x: valueX, y: valueY};
  }

  function transfer(points, landing, elapsed, apiReading) {
    const active = stage === 2 && elapsed >= 0.45 && elapsed < 1.76;
    const filling = stage === 2 && elapsed < 1.36 && !apiReading;
    targets.sum.classList.toggle('in-transit', filling);
    targets.result.classList.toggle('in-transit', filling);
    if (!active && !flying) return;
    flying = active;
    if (!flight.measure() || !active) return;

    if (!transferLayout || transferLayout.width !== flight.w || transferLayout.height !== flight.h) {
      const overlay = flight.canvas.getBoundingClientRect();
      const drawing = canvas.getBoundingClientRect();
      const inText = element => {
        const r = element.getBoundingClientRect();
        return {x: r.left - overlay.left + r.width / 2, y: r.top - overlay.top + r.height / 2};
      };
      transferLayout = {
        width: flight.w, height: flight.h, dx: drawing.left - overlay.left, dy: drawing.top - overlay.top,
        sum: inText(targets.sum), result: inText(targets.result),
      };
    }
    const {dx, dy, sum: fraction, result} = transferLayout;
    const onCanvas = p => ({x: p.x + dx, y: p.y + dy});
    if (elapsed < 1.36 && points.length) {
      const i = elapsed < 0.9 ? 0 : Math.min(1, points.length - 1);
      const p = points[i];
      kit.flyNumber(flight, p.value, onCanvas(p), fraction, (elapsed - (i ? 0.9 : 0.45)) / 0.45);
    } else {
      const aim = onCanvas(landing);

      kit.flyNumber(flight, kurtosis.toFixed(2), result, aim, (elapsed - 1.36) / 0.4, {lift: 1.45});
    }
  }

  Scene.register('kurtosis-definition', {
    setup({slide, panel}) {
      canvas = panel.querySelector('[data-scene]');
      scene = kit.surface(canvas);
      flight = kit.surface(slide.querySelector('[data-flight]'));
      targets = {
        sum: slide.querySelector('[data-sum]'),
        count: slide.querySelector('[data-count]'),
        result: slide.querySelector('[data-result]'),
      };
      targets.sum.textContent = String(sum);
      targets.count.textContent = String(samples.length);
      targets.result.textContent = kurtosis.toFixed(2);
      stage = 0;
      flying = false;
      transferLayout = null;
      origin = settleFrom = held = 7;
    },
    step(n, api) {
      const now = api.stepStarted;
      const previous = stage && now ? position(now, api.previousStepStarted) : 7;
      if (n === 2) {
        settleFrom = previous;
        held = Math.ceil(previous);
        // Settle on a zero so the newest bar can resume without a jump.
        while (powers[kit.mod(held, samples.length)]) held++;
      } else {
        origin = previous;
      }
      stage = n;
      instant = api.instantStep;
      transferLayout = null;
    },
    draw(api, t) {
      if (!scene.measure()) return;
      const elapsed = api.instantStep ? 3 : Math.max(0, t - api.stepStarted);
      const layout = getLayout(scene, api.reading(), stage === 4);
      const regions = api.reading() ? '[[0,0,1,1]]' : '[[0,0.472,0.72,0.84],[0.75,0,0.805,0.84],[0.81,0.19,1,0.36]]';
      canvas.dataset.importantRegions = stage === 4 ? regions : regions.replaceAll('0.84', '0.985');
      const heldWindow = stage === 2 && !instant && elapsed >= 0.42 && elapsed <= holdUntil;
      const end = position(t, api.stepStarted);
      const points = drawWindow(scene, layout, end, heldWindow);
      const landing = ruler(scene, layout, elapsed);
      transfer(points, landing, elapsed, api.reading());
    },
    dispose() {
      scene = flight = canvas = targets = transferLayout = null;
    },
  });
})();
